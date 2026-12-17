#!/usr/bin/env python
"""
extract_vocab_context.py
────────────────────────
Extract all sentences (from OCR text) that contain a word in vocab_filtered.txt.

For each filtered-vocab word, collect example sentences that use it, so the
word can be fixed with real context.

Output: work_dir/vocab_context.json
        { "word": [ {"sentence": "...", "file": "..."}, ... ], ... }
"""

import re
import json
from pathlib import Path
from collections import defaultdict

from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parents[2]
WORK_DIR = BASE_DIR / "work_dir"

INPUT_DIRS = [WORK_DIR / "ocr_res", WORK_DIR / "pdf_text"]
VOCAB_FILTERED = WORK_DIR / "vocab_filtered.txt"
OUTPUT_FILE = WORK_DIR / "vocab_context.json"

MAX_SENTENCES_PER_WORD = 20


def remove_tags(text: str) -> str:
    """Remove OCR page tags like '--- Page 1 ---'."""
    text = re.sub(r'---\s*Page\s+\d+\s*---', '', text, flags=re.IGNORECASE)
    return text


def split_lines(text: str) -> list[str]:
    """Treat each non-empty line as a sentence."""
    lines = [ln.strip() for ln in text.split('\n')]
    return [ln for ln in lines if len(ln) > 10]


def load_filtered_vocab() -> set:
    """Load words from vocab_filtered.txt (first column)."""
    words = set()
    with open(VOCAB_FILTERED, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            word = line.split("\t")[0].strip()
            if word:
                words.add(word)
    return words


def main():
    if not VOCAB_FILTERED.exists():
        print(f"Vocab filtered not found: {VOCAB_FILTERED}")
        return

    vocab = load_filtered_vocab()
    # Lowercase lookup for case-insensitive matching
    vocab_lower = {w.lower(): w for w in vocab}
    print(f"Loaded {len(vocab)} filtered vocab words")

    files = []
    for d in INPUT_DIRS:
        if d.exists():
            files.extend(sorted(d.glob("*.txt")))
    print(f"Scanning {len(files)} text files...")

    context = defaultdict(list)

    for fp in tqdm(files, desc="Extracting"):
        try:
            text = fp.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue

        text = remove_tags(text)
        for sentence in split_lines(text):
            tokens = re.findall(r'\S+', sentence)
            seen = set()
            for tok in tokens:
                key = tok.strip('.,;:!?()[]{}"\'').lower()
                if key in vocab_lower and key not in seen:
                    seen.add(key)
                    word = vocab_lower[key]
                    if len(context[word]) < MAX_SENTENCES_PER_WORD:
                        context[word].append({
                            "sentence": sentence,
                            "file": fp.name
                        })

    # Convert to regular dict
    result = dict(context)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    words_found = len(result)
    total_sentences = sum(len(v) for v in result.values())
    print(f"\nDone. {words_found} words have context, {total_sentences} sentences total")
    print(f"Saved -> {OUTPUT_FILE}")


if __name__ == "__main__":
    main()