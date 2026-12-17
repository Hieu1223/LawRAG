"""Measure dictionary coverage on the saved PDF extraction and OCR outputs."""

import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

from src.process.filter_vocab import LEGAL_ABBREVIATIONS, load_dictionary


WORK_DIR = Path(__file__).resolve().parents[2] / "work_dir"
OCR_METADATA = re.compile(
    r"<(?:[xy]_[\d.]+|class_[^>\n]+)>|^--- Page \d+ ---[ \t]*(?:\nFAILED(?=\n\n|\n?\Z))?$",
    re.MULTILINE,
)
WORDS = re.compile(r"[^\W\d_]+", re.UNICODE)
HAS_CONTENT = re.compile(r"\w|\ufffd")
CONTROLS = re.compile("[" + re.escape("".join(
    char for char in map(chr, range(sys.maxunicode + 1))
    if char not in "\n\t" and unicodedata.category(char) in {"Cc", "Cf"}
)) + "]")


def normalize(text):
    # Keep layout whitespace. Remove format and other control characters explicitly.
    return unicodedata.normalize("NFC", CONTROLS.sub("", text))


def collect_tokens(text, counts):
    counts.update(WORDS.findall(text.lower()))


def summarize(counts, dictionary):
    unknown = counts.keys() - dictionary
    total = sum(counts.values())
    outside = sum(counts[word] for word in unknown)
    return {
        "tokens": total,
        "outside_dictionary": outside,
        "outside_dictionary_pct": round(100 * outside / total, 4) if total else None,
        "most_frequent_outside_dictionary": sorted(
            ((word, counts[word]) for word in unknown),
            key=lambda item: (-item[1], item[0]),
        )[:80],
    }


def main():
    pdf_dir = WORK_DIR / "pdf"
    counts = Counter()
    tokens = {group: Counter() for group in (
        "embedded_text", "ocr_blank_extraction", "ocr_embedded_text", "ocr_missing_extraction"
    )}
    file_groups = Counter()
    for pdf in sorted(pdf_dir.glob("*.pdf")):
        counts["pdfs"] += 1
        extracted_path = WORK_DIR / "pdf_text" / pdf.with_suffix(".txt").name
        ocr_path = WORK_DIR / "ocr_res" / extracted_path.name
        group = "missing_extraction"
        if extracted_path.is_file():
            extracted = normalize(extracted_path.read_text(encoding="utf-8-sig"))
            group = "embedded_text" if HAS_CONTENT.search(extracted) else "blank_extraction"
            if group == "embedded_text":
                collect_tokens(extracted, tokens[group])
                file_groups[group] += 1
        counts[group] += 1
        if ocr_path.is_file():
            counts["ocr_files"] += 1
            counts["ocr_file_for_" + group] += 1
            ocr = normalize(OCR_METADATA.sub(" ", ocr_path.read_text(encoding="utf-8-sig")))
            if HAS_CONTENT.search(ocr):
                collect_tokens(ocr, tokens["ocr_" + group])
                file_groups["ocr_" + group] += 1
            else:
                counts["empty_ocr_files"] += 1

    if not counts["pdfs"]:
        raise SystemExit(f"No PDFs in {pdf_dir}")
    dictionary = {normalize(word) for word in load_dictionary() | LEGAL_ABBREVIATIONS}
    print(json.dumps({
        "counts": counts,
        "groups": {
            group: {"documents": file_groups[group], **summarize(words, dictionary)}
            for group, words in tokens.items()
        },
    }, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
