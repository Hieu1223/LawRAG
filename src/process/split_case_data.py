#!/usr/bin/env python
"""
split_case_data.py
──────────────────
Split a corrected Vietnamese court-verdict text file into 3 sections and
strip all OCR tags (<x_..>, <y_..>, <class_..>, ...).

Sections:
  1. DAU_VU_AN   : "TÒA ÁN NHÂN DÂN"  → trước "NỘI DUNG VỤ ÁN"
  2. NOI_DUNG    : "NỘI DUNG VỤ ÁN"    → trước "QUYẾT ĐỊNH"
  3. QUYET_DINH  : "QUYẾT ĐỊNH"        → hết file

Output: work_dir/split_case/{filename}.json

Usage:
    python src/process/split_case_data.py
    python src/process/split_case_data.py --input-dir work_dir/fix_sentence
    python src/process/split_case_data.py --file <name>.txt
"""

import re
import sys
import json
import argparse
import unicodedata
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
WORK_DIR = BASE_DIR / "work_dir"
INPUT_DIR = WORK_DIR / "fix_sentence"
OUTPUT_DIR = WORK_DIR / "split_case"

TAG_RE = re.compile(r"<[^>]+>")


def strip_tags(text: str) -> str:
    """Remove all OCR tags like <x_0.1>, <y_0.2>, <class_Text>."""
    return TAG_RE.sub("", text)


def strip_diacritics(text: str) -> str:
    nfkd = unicodedata.normalize("NFD", text)
    result = "".join(c for c in nfkd if unicodedata.category(c) != "Mn")
    return result.replace("Đ", "D").replace("đ", "d")


def norm(line: str) -> str:
    s = re.sub(r"^#{1,6}\s*", "", line.strip())
    s = s.replace("*", "").replace("\\", "").strip()
    return strip_diacritics(s).upper()


def is_heading_style(line: str, max_content_len: int = 40) -> bool:
    stripped = line.strip()
    if re.match(r"^\s*#{1,6}\s", stripped):
        return True
    content = re.sub(r"^#{1,6}\s*", "", stripped)
    content = content.replace("*", "").replace("\\", "").strip()
    content_n = strip_diacritics(content).upper().rstrip(":").strip()
    return len(content_n) <= max_content_len


def find_header(lines: list[str], keywords: list[str], start: int = 0,
                require_heading: bool = False) -> int:
    for i in range(start, len(lines)):
        n = norm(lines[i])
        if all(kw in n for kw in keywords):
            if not require_heading or is_heading_style(lines[i]):
                return i
    return -1


def find_quyet_dinh(lines: list[str], start: int = 0) -> int:
    """Find the QUYẾT ĐỊNH section start.

    Priority: standalone 'QUYẾT ĐỊNH' header → 'TUYÊN BỐ' → 'VÌ CÁC LÝ DO TRÊN'
    → 'NƠI NHẬN' (last resort for cassation/appeal files that dropped the header).
    """
    # 1. Standalone QUYẾT ĐỊNH heading
    for i in range(start, len(lines)):
        n = norm(lines[i])
        if "QUYET DINH" not in n:
            continue
        if not is_heading_style(lines[i]):
            continue
        cleaned = re.sub(r'^\s*[\[\(]?\s*\d+\s*[\]\)]?\s*\.?\s*', '', n)
        cleaned = re.sub(r'^VE\s+', '', cleaned)
        cleaned = cleaned.strip(': .')
        if cleaned.startswith("QUYET DINH"):
            return i
    # 2. Fallback markers (common when OCR drops the header)
    for kw in (["TUYEN BO"], ["VI CAC LY DO TREN"], ["NOI NHAN"]):
        idx = find_header(lines, kw, start)
        if idx >= 0:
            return idx
    return -1


def split_sections(text: str) -> dict:
    text = strip_tags(text)
    lines = text.split("\n")

    i_court = find_header(lines, ["TOA AN NHAN DAN"])
    # NỘI DUNG VỤ ÁN → fallback to standalone 'NỘI DUNG' → 'BẢN ÁN'
    i_noi = find_header(lines, ["NOI DUNG", "VU AN"], max(i_court, 0))
    if i_noi < 0:
        i_noi = find_header(lines, ["NOI DUNG"], max(i_court, 0), require_heading=True)
    if i_noi < 0:
        i_noi = find_header(lines, ["BAN AN"], max(i_court, 0), require_heading=True)
    i_qd = find_quyet_dinh(lines, max(i_noi, 0) if i_noi >= 0 else 0)

    missing = []
    if i_court < 0:
        missing.append("DAU_VU_AN (TÒA ÁN NHÂN DÂN not found)")
    if i_noi < 0:
        missing.append("NOI_DUNG_VU_AN")
    if i_qd < 0:
        missing.append("QUYET_DINH")

    def extract(start: int, end: int) -> str | None:
        if start < 0 or end < 0 or start >= end:
            return None
        s = "\n".join(lines[start:end]).strip()
        return s or None

    dau_end = i_noi if i_noi >= 0 else len(lines)

    return {
        "DAU_VU_AN": extract(i_court, dau_end) if i_court >= 0 else None,
        "NOI_DUNG_VU_AN": extract(i_noi, i_qd) if i_noi >= 0 and i_qd >= 0 else None,
        "QUYET_DINH": extract(i_qd, len(lines)) if i_qd >= 0 else None,
        "_missing": missing,
        "_lines": {"court": i_court, "noi_dung": i_noi, "quyet_dinh": i_qd},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Split court-verdict text into 3 sections, strip tags.")
    ap.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    ap.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    ap.add_argument("--file", help="Process a single file")
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    files = [args.input_dir / args.file] if args.file else sorted(args.input_dir.glob("*.txt"))
    print(f"Processing {len(files)} file(s) from {args.input_dir}")

    saved = 0
    issues = []
    for fp in files:
        if not fp.exists():
            continue
        rec = split_sections(fp.read_text(encoding="utf-8", errors="ignore"))
        if rec["_missing"]:
            issues.append((fp.name, rec["_missing"]))
            continue
        out = args.output_dir / (fp.stem + ".json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"filename": fp.name, **{k: v for k, v in rec.items() if not k.startswith("_")}},
                      f, ensure_ascii=False, indent=2)
        saved += 1

    ok = len(files) - len(issues)
    print(f"Saved {saved} JSON file(s) -> {args.output_dir}")
    print(f"OK: {ok}/{len(files)}, failed: {len(issues)}")

    # Save failed list
    failed_path = args.output_dir / "failed.txt"
    with open(failed_path, "w", encoding="utf-8") as f:
        for fname, fields in issues:
            f.write(f"{fname}\t{', '.join(fields)}\n")
    if issues:
        print(f"Failed list -> {failed_path}")

    if issues:
        by_field: dict[str, int] = {}
        for _, fields in issues:
            for fld in fields:
                key = fld.split(" ")[0]
                by_field[key] = by_field.get(key, 0) + 1
        print("Failures by field:", by_field)
    return 0


if __name__ == "__main__":
    sys.exit(main())