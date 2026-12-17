#!/usr/bin/env python
"""
fix_sentences_nim.py
────────────────────
Correct OCR-induced spelling / diacritic mistakes in Vietnamese text using the
local HuggingFace model `bmd1905/vietnamese-correction-v2` (mbart, 0.4B), with
a CONSERVATIVE word-level merge (only genuine spelling/diacritic fixes accepted;
structural changes rejected). Preserves casing, markdown, legal identifiers.

Adapted from ref/code/fix_grammar_ocr.py for ocr_res / pdf_text files.

Usage:
    python src/process/fix_sentences_nim.py
    python src/process/fix_sentences_nim.py --file <name>.txt
    python src/process/fix_sentences_nim.py --dry-run

Requires: pip install transformers torch sentencepiece protobuf
"""

import sys
import re
import argparse
import unicodedata
from pathlib import Path
from difflib import SequenceMatcher

from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parents[2]
WORK_DIR = BASE_DIR / "work_dir"

INPUT_DIR = WORK_DIR / "ocr_res"
PDF_TEXT_DIR = WORK_DIR / "pdf_text"
OUTPUT_DIR = WORK_DIR / "fix_sentence"
DB_PATH = WORK_DIR / "file_index.sqlite"
CACHE_DB = WORK_DIR / "fix_sentence_cache.sqlite"
MODEL_NAME = "bmd1905/vietnamese-correction-v2"

MAX_SEG_CHARS = 450
MAX_NEW_TOKENS = 600
BATCH_SIZE = 64

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# TEXT NORMALISATION HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _remove_diacritics(text: str) -> str:
    nfkd = unicodedata.normalize("NFD", text)
    return "".join(c for c in nfkd if unicodedata.category(c) != "Mn")


def _strip_md(word: str) -> str:
    word = word.replace("\\*", "").replace("*", "").replace("\\", "")
    return word.strip("\"'\u201c\u201d")


def _norm(word: str) -> str:
    return _remove_diacritics(_strip_md(word)).lower()


def _edit_distance(a: str, b: str) -> int:
    if len(a) < len(b):
        return _edit_distance(b, a)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        curr = [i + 1]
        for j, cb in enumerate(b):
            curr.append(min(
                prev[j + 1] + 1,
                curr[j] + 1,
                prev[j] + (ca != cb),
            ))
        prev = curr
    return prev[-1]


# ══════════════════════════════════════════════════════════════════════════════
# CASE HANDLING
# ══════════════════════════════════════════════════════════════════════════════

def _case_type(word: str) -> str:
    alpha = [c for c in word if c.isalpha()]
    if not alpha:
        return "none"
    if all(c.isupper() for c in alpha):
        return "upper"
    if all(c.islower() for c in alpha):
        return "lower"
    if alpha[0].isupper() and all(c.islower() for c in alpha[1:]):
        return "title"
    return "mixed"


def _apply_case(word: str, ct: str) -> str:
    if ct == "upper":
        return word.upper()
    if ct == "lower":
        return word.lower()
    if ct == "title":
        result = []
        first = True
        for c in word:
            if c.isalpha() and first:
                result.append(c.upper()); first = False
            elif c.isalpha():
                result.append(c.lower())
            else:
                result.append(c)
        return "".join(result)
    return word


# ══════════════════════════════════════════════════════════════════════════════
# CONSERVATIVE WORD-LEVEL MERGE
# ══════════════════════════════════════════════════════════════════════════════

def _is_valid_correction(orig_clean: str, corr_clean: str) -> bool:
    if orig_clean == corr_clean:
        return False
    o = orig_clean.rstrip(".,;:!?")
    c = corr_clean.rstrip(".,;:!?")
    if o == c:
        return False
    if not o or not c:
        return False
    o_base = _remove_diacritics(o).lower()
    c_base = _remove_diacritics(c).lower()
    if o_base == c_base:
        return True
    o_nonalnum = set(ch for ch in o if not ch.isalnum())
    c_nonalnum = set(ch for ch in c if not ch.isalnum())
    if c_nonalnum - o_nonalnum:
        return False
    dist = _edit_distance(o_base, c_base)
    max_len = max(len(o_base), len(c_base))
    if max_len == 0:
        return False
    if dist <= 2 and dist / max_len < 0.4:
        return True
    return False


def _is_word_split(orig_word: str, corr_words: list[str]) -> bool:
    o_base = _remove_diacritics(_strip_md(orig_word)).lower()
    c_base = _remove_diacritics("".join(_strip_md(w) for w in corr_words)).lower()
    if not o_base or not c_base:
        return False
    if o_base == c_base:
        return True
    dist = _edit_distance(o_base, c_base)
    max_len = max(len(o_base), len(c_base))
    return dist <= 2 and dist / max_len < 0.35


def _apply_case_to_words(words: list[str], case_type: str) -> list[str]:
    if case_type in ("none", "mixed"):
        return words
    return [_apply_case(w, case_type) for w in words]


def conservative_merge(original: str, corrected: str) -> str:
    """Merge *corrected* into *original* at word level, accepting only valid fixes."""
    if original == corrected:
        return original
    orig_words = original.split()
    corr_words = corrected.split()
    if not orig_words or not corr_words:
        return original
    if len(corr_words) < len(orig_words) * 0.6:
        return original

    sm = SequenceMatcher(
        None,
        [_norm(w) for w in orig_words],
        [_norm(w) for w in corr_words],
    )

    result = list(orig_words)
    offset = 0

    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            for k in range(i2 - i1):
                ow = orig_words[i1 + k]
                cw = corr_words[j1 + k]
                ow_clean = _strip_md(ow)
                cw_clean = _strip_md(cw)
                if ow_clean != cw_clean and _is_valid_correction(ow_clean, cw_clean):
                    md_prefix = ow[: len(ow) - len(ow.lstrip("*\\"))]
                    stripped_right = ow.rstrip("*\\\"")
                    md_suffix = ow[len(stripped_right):] if stripped_right != ow else ""
                    orig_trail = ""
                    for ch in reversed(ow_clean):
                        if ch in ".,;:!?)\"'""":
                            orig_trail = ch + orig_trail
                        else:
                            break
                    core_orig = ow_clean[: len(ow_clean) - len(orig_trail)] if orig_trail else ow_clean
                    core_corr = cw_clean.rstrip(".,;:!?)\"'""")
                    if not core_corr:
                        continue
                    ct = _case_type(core_orig)
                    if ct not in ("none", "mixed"):
                        core_corr = _apply_case(core_corr, ct)
                    result[i1 + k + offset] = md_prefix + core_corr + orig_trail + md_suffix
            continue

        orig_span = i2 - i1
        corr_span = j2 - j1

        if op == "replace" and orig_span == corr_span:
            for k in range(orig_span):
                ow = orig_words[i1 + k]
                cw = corr_words[j1 + k]
                ow_clean = _strip_md(ow)
                cw_clean = _strip_md(cw)
                if _is_valid_correction(ow_clean, cw_clean):
                    md_prefix = ow[: len(ow) - len(ow.lstrip("*\\"))]
                    stripped_right = ow.rstrip("*\\\"")
                    md_suffix = ow[len(stripped_right):] if stripped_right != ow else ""
                    orig_trail = ""
                    for ch in reversed(ow_clean):
                        if ch in ".,;:!?)\"'""":
                            orig_trail = ch + orig_trail
                        else:
                            break
                    core_orig = ow_clean[: len(ow_clean) - len(orig_trail)] if orig_trail else ow_clean
                    core_corr = cw_clean.rstrip(".,;:!?)\"'""")
                    if not core_corr:
                        continue
                    ct = _case_type(core_orig)
                    if ct not in ("none", "mixed"):
                        core_corr = _apply_case(core_corr, ct)
                    result[i1 + k + offset] = md_prefix + core_corr + orig_trail + md_suffix

        elif op == "replace" and orig_span == 1 and corr_span > 1:
            ow = orig_words[i1]
            cws = corr_words[j1:j2]
            if _is_word_split(ow, cws):
                ow_clean = _strip_md(ow)
                md_prefix = ow[: len(ow) - len(ow.lstrip("*\\"))]
                stripped_right = ow.rstrip("*\\\"")
                md_suffix = ow[len(stripped_right):] if stripped_right != ow else ""
                orig_trail = ""
                for ch in reversed(ow_clean):
                    if ch in ".,;:!?)\"'""":
                        orig_trail = ch + orig_trail
                    else:
                        break
                ct = _case_type(ow_clean)
                fixed = _apply_case_to_words(
                    [_strip_md(w).rstrip(".,;:!?)\"'""") for w in cws], ct
                )
                replacement = md_prefix + " ".join(fixed) + orig_trail + md_suffix
                idx = i1 + offset
                result[idx:idx + 1] = [replacement]

    return " ".join(result)


# ══════════════════════════════════════════════════════════════════════════════
# LINE / SEGMENT SPLITTING
# ══════════════════════════════════════════════════════════════════════════════

_SKIP_LINE_RE = re.compile(r"^\s*$|^\{?\d+\}?-{3,}\s*$")

_MD_PREFIX_RE = re.compile(
    r"^("
    r"#{1,6}\s+"
    r"|(?:\s*[-*+]\s+)+"
    r"|\s*\d+\.\s+"
    r"|\s*>\s+"
    r")?"
)


def _split_line(line: str) -> tuple[str, str]:
    m = _MD_PREFIX_RE.match(line)
    if m and m.group(0):
        return m.group(0), line[len(m.group(0)):]
    return "", line


def _segment_text(text: str, max_chars: int = MAX_SEG_CHARS) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    parts = re.split(r"(?<=[.;!?])\s+", text)
    segs: list[str] = []
    buf = ""
    for p in parts:
        if len(buf) + len(p) + 1 > max_chars and buf:
            segs.append(buf.strip())
            buf = p
        else:
            buf = (buf + " " + p) if buf else p
    if buf.strip():
        segs.append(buf.strip())
    final: list[str] = []
    for seg in segs:
        if len(seg) <= max_chars:
            final.append(seg)
        else:
            sub = re.split(r"(?<=,)\s+", seg)
            buf2 = ""
            for s in sub:
                if len(buf2) + len(s) + 1 > max_chars and buf2:
                    final.append(buf2.strip())
                    buf2 = s
                else:
                    buf2 = (buf2 + " " + s) if buf2 else s
            if buf2.strip():
                final.append(buf2.strip())
    return final if final else [text]


def _clean_for_model(text: str) -> str:
    text = text.replace("\\*", "")
    text = re.sub(r"\*{1,3}", "", text)
    return text


# ══════════════════════════════════════════════════════════════════════════════
# MODEL
# ══════════════════════════════════════════════════════════════════════════════

def init_model():
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    import torch
    print(f"   Loading model: {MODEL_NAME} ...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    use_cuda = torch.cuda.is_available()
    if use_cuda:
        from transformers import BitsAndBytesConfig
        print(f"   GPU: {torch.cuda.get_device_name(0)} - loading in 8-bit")
        quant = BitsAndBytesConfig(load_in_8bit=True)
        model = AutoModelForSeq2SeqLM.from_pretrained(
            MODEL_NAME, quantization_config=quant, device_map="auto"
        )
    else:
        print("   CUDA not available - falling back to CPU (fp32)")
        model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
        model.to("cpu")

    model.eval()
    print("   Model loaded.")
    return (tokenizer, model)


def correct_segments(corrector, segments: list[str], batch_size: int = BATCH_SIZE) -> list[str]:
    import torch
    import io
    import contextlib
    tokenizer, model = corrector
    if not segments:
        return []
    device = getattr(model, "device", None)
    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")
    results: list[str] = []
    n_batches = (len(segments) + batch_size - 1) // batch_size
    for i in tqdm(range(0, len(segments), batch_size), total=n_batches,
                  desc="   Correcting", leave=False):
        batch = segments[i: i + batch_size]
        inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad(), contextlib.redirect_stderr(io.StringIO()):
            outputs = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS)
        decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        results.extend(decoded)
        # Free batch data only; model weights stay resident on GPU
        del inputs, outputs, decoded
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return results


# ══════════════════════════════════════════════════════════════════════════════
# FILE PROCESSING
# ══════════════════════════════════════════════════════════════════════════════

def process_file(corrector, filepath: Path, output_dir: Path,
                 dry_run: bool = False, batch_size: int = BATCH_SIZE,
                 cache_conn=None, out_rel: Path | None = None) -> bool:
    print(f"\n  {filepath.name}")
    text = filepath.read_text(encoding="utf-8")
    if not text.strip():
        print("   (empty, skipping)")
        return False

    lines = text.split("\n")

    tasks: list[tuple[int, int, str, str, str]] = []
    for li, line in enumerate(lines):
        if _SKIP_LINE_RE.match(line):
            continue
        prefix, content = _split_line(line)
        if not content.strip():
            continue
        segments = _segment_text(content.strip())
        for si, seg in enumerate(segments):
            cleaned = _clean_for_model(seg)
            if cleaned.strip():
                tasks.append((li, si, prefix, seg, cleaned))

    if not tasks:
        print("   (no correctable content)")
        return False

    print(f"   {len(tasks)} segment(s) across {len(lines)} lines")

    # Check cache: orig_seg -> fixed merged segment
    merged: list[str] = list(range(len(tasks)))  # placeholder
    merged = [None] * len(tasks)  # type: ignore
    to_correct: list[int] = []
    for idx, (li, si, prefix, orig_seg, cleaned) in enumerate(tasks):
        cached = None
        if cache_conn is not None:
            row = cache_conn.execute(
                "SELECT fixed FROM sentence_cache WHERE sentence=?", (orig_seg,)
            ).fetchone()
            if row:
                cached = row[0]
        if cached is not None:
            merged[idx] = cached
        else:
            to_correct.append(idx)

    # Run model only on cache misses
    if to_correct:
        miss_cleaned = [tasks[i][4] for i in to_correct]
        corrected_texts = correct_segments(corrector, miss_cleaned, batch_size)
        for i, corrected in zip(to_correct, corrected_texts):
            orig_seg = tasks[i][3]
            m = conservative_merge(orig_seg, corrected)
            merged[i] = m
            if cache_conn is not None and not dry_run:
                cache_conn.execute(
                    "INSERT OR REPLACE INTO sentence_cache (sentence, fixed) VALUES (?, ?)",
                    (orig_seg, m),
                )

    if cache_conn is not None and not dry_run:
        cache_conn.commit()

    changes = sum(1 for t, m in zip(tasks, merged) if t[3] != m)
    print(f"   {changes}/{len(tasks)} segments corrected ({len(to_correct)} via model, {len(tasks)-len(to_correct)} cached)")

    line_parts: dict[int, list[tuple[int, str, str]]] = {}
    for (li, si, prefix, _o, _c), m in zip(tasks, merged):
        line_parts.setdefault(li, []).append((si, prefix, m))

    output_lines = list(lines)
    for li, parts in line_parts.items():
        parts.sort(key=lambda x: x[0])
        prefix = parts[0][1]
        joined = " ".join(p[2] for p in parts)
        output_lines[li] = prefix + joined

    fixed_text = "\n".join(output_lines)

    fixed_text = re.sub(r'\n*\s*\{?\d+\}?-{3,}\s*\n*', '\n\n', fixed_text)
    fixed_text = fixed_text.strip() + '\n'

    ratio = len(fixed_text) / max(len(text), 1)
    if ratio < 0.7:
        print(f"   Warning: output is {ratio:.0%} of original — review!")

    if dry_run:
        print(f"   [DRY-RUN] {changes} corrections would be applied")
    else:
        out_path = output_dir / (out_rel if out_rel else filepath.name)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(fixed_text, encoding="utf-8")
        print(f"   Saved -> {out_path}")

    return True


# ══════════════════════════════════════════════════════════════════════════════
# SENTENCE CACHE (sqlite: sentence -> fixed)
# ══════════════════════════════════════════════════════════════════════════════

def init_cache() -> "sqlite3.Connection":
    import sqlite3
    conn = sqlite3.connect(CACHE_DB)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS sentence_cache "
        "(sentence TEXT PRIMARY KEY, fixed TEXT)"
    )
    conn.commit()
    return conn


def prefill_cache(cache_conn, input_dir: Path, output_dir: Path) -> int:
    """Populate cache from already-corrected files (orig segment -> fixed segment)."""
    if not output_dir.exists():
        return 0
    inserted = 0
    for out_file in output_dir.rglob("*.txt"):
        rel = out_file.relative_to(output_dir)
        orig_file = input_dir / rel
        if not orig_file.exists():
            continue
        orig_lines = orig_file.read_text(encoding="utf-8").split("\n")
        fix_lines = out_file.read_text(encoding="utf-8").split("\n")
        for oline, fline in zip(orig_lines, fix_lines):
            if oline == fline:
                continue
            _, ocontent = _split_line(oline)
            _, fcontent = _split_line(fline)
            o_segs = _segment_text(ocontent.strip()) if ocontent.strip() else []
            f_segs = _segment_text(fcontent.strip()) if fcontent.strip() else []
            for o_seg, f_seg in zip(o_segs, f_segs):
                if o_seg != f_seg:
                    cache_conn.execute(
                        "INSERT OR REPLACE INTO sentence_cache (sentence, fixed) VALUES (?, ?)",
                        (o_seg, f_seg),
                    )
                    inserted += 1
    cache_conn.commit()
    return inserted


# ══════════════════════════════════════════════════════════════════════════════
# CATEGORY MAP (from file_index.sqlite)
# ══════════════════════════════════════════════════════════════════════════════

def load_category_map() -> dict[str, str]:
    """Map ocr/pdf file stem (lower) -> category via file_index.sqlite."""
    import sqlite3
    stem_cat: dict[str, str] = {}
    if not DB_PATH.exists():
        return stem_cat
    try:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("SELECT pdf_path, category FROM html_to_pdf WHERE pdf_path IS NOT NULL")
        for pdf_path, category in cur.fetchall():
            stem = Path(pdf_path).stem.lower()
            stem_cat[stem] = category
        conn.close()
    except Exception:
        pass
    return stem_cat


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Fix OCR spelling/diacritics in Vietnamese text (local model, conservative merge)."
    )
    parser.add_argument("--file", type=str, default=None, help="Process only this filename")
    parser.add_argument("--dry-run", action="store_true", help="Preview without writing")
    parser.add_argument("--input-dir", type=str, default=None, help=f"Input directory (default: {INPUT_DIR})")
    parser.add_argument("--output-dir", type=str, default=None, help=f"Output directory (default: {OUTPUT_DIR})")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help=f"Batch size (default: {BATCH_SIZE})")
    parser.add_argument("--category", type=str, default="hinh_su",
                        help="Category to process (default: hinh_su). Use 'all' for every category.")
    args = parser.parse_args()

    input_dir = Path(args.input_dir) if args.input_dir else INPUT_DIR
    output_dir = Path(args.output_dir) if args.output_dir else OUTPUT_DIR

    # Sources to process: (input_dir, output_dir). Default = ocr_res + pdf_text.
    if args.input_dir or args.file:
        sources = [(input_dir, output_dir)]
    else:
        sources = [
            (INPUT_DIR, OUTPUT_DIR),
            (PDF_TEXT_DIR, OUTPUT_DIR / "pdf_text"),
        ]

    print("OCR Corrector (local model, conservative merge)")
    print(f"   Model      : {MODEL_NAME}")
    print(f"   Sources    : {len(sources)}")
    for ind, outd in sources:
        print(f"     - {ind.name} -> {outd}")
    print(f"   Batch size : {args.batch_size}")
    print(f"   Dry run    : {args.dry_run}")

    corrector = init_model()

    # Init sentence cache (shared across sources) and prefill from existing outputs
    cache_conn = init_cache()
    if not args.dry_run:
        total_prefill = 0
        for _ind, outd in sources:
            total_prefill += prefill_cache(cache_conn, _ind, outd)
        print(f"   Cache      : {total_prefill} sentence fix(es) prefilled from existing outputs")

    total_success = 0
    total_failed = 0
    total_files = 0

    # Recursively process passes until the whole folder is done (pending == 0)
    MAX_PASSES = 10
    for pass_i in range(MAX_PASSES):
        pass_processed = 0
        for ind, outd in sources:
            if args.file:
                target = ind / args.file
                if not target.exists():
                    continue
                files = [target]
            else:
                files = sorted(ind.rglob("*.txt"))  # recursive
                if args.category and args.category.lower() != "all":
                    cat = args.category.lower()
                    cat_map = load_category_map()
                    if cat_map:
                        files = [f for f in files if cat_map.get(f.stem.lower()) == cat]

            # Skip files whose corrected output already exists
            if not args.dry_run:
                pending = []
                skipped = 0
                for f in files:
                    rel = f.relative_to(ind) if not args.file else Path(f.name)
                    if (outd / rel).exists():
                        skipped += 1
                    else:
                        pending.append(f)
                if skipped and pass_i == 0:
                    print(f"   [{ind.name}] skipping {skipped} already-corrected file(s)")
                files = pending

            if not files:
                continue

            pass_processed += len(files)
            total_files += len(files)
            for f in tqdm(files, desc=f"   {ind.name} (pass {pass_i+1})", disable=len(files) == 1):
                try:
                    rel = f.relative_to(ind) if not args.file else Path(f.name)
                    if process_file(corrector, f, outd, out_rel=rel,
                                    dry_run=args.dry_run, batch_size=args.batch_size,
                                    cache_conn=cache_conn):
                        total_success += 1
                except KeyboardInterrupt:
                    print("\n\nInterrupted.")
                    cache_conn.close()
                    return
                except Exception as e:
                    print(f"   Error: {f.name}: {e}")
                    import traceback; traceback.print_exc()
                    total_failed += 1

        if pass_processed == 0:
            break  # whole folder processed

    cache_conn.close()
    print(f"\n{'=' * 50}")
    print(f"Done.  Processed: {total_success}  |  Failed: {total_failed}  |  Total: {total_files}")


if __name__ == "__main__":
    main()