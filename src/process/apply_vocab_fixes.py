#!/usr/bin/env python
"""
apply_vocab_fixes.py
────────────────────
Apply vocabulary fixes (rule-based + LLM-based) to OCR text files.

Loads fixes from:
  - work_dir/fix_vocab/vocab_fixes.txt (rule-based)
  - work_dir/fix_vocab/vocab_nim_fixes.txt (LLM-based)

Applies corrections using word-boundary replacement to avoid partial matches.

Usage:
    python src/process/apply_vocab_fixes.py
    python src/process/apply_vocab_fixes.py --input-dir ./work_dir/ocr_res --output-dir ./work_dir/ocr_fixed
    python src/process/apply_vocab_fixes.py --file <name>.txt
"""

import re
import sys
import argparse
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[3]
WORK_DIR = BASE_DIR / "work_dir"
OCR_DIR = WORK_DIR / "ocr_res"
FIXED_DIR = WORK_DIR / "ocr_fixed"
RULE_FIX_FILE = WORK_DIR / "fix_vocab" / "vocab_fixes.txt"
NIM_FIX_FILE = WORK_DIR / "fix_vocab" / "vocab_nim_fixes.txt"


def load_vocab_fixes(rule_file: Path, nim_file: Path) -> dict[str, str]:
    """Load vocabulary fixes from both rule-based and NIM-based fix files."""
    fixes = {}
    
    for fix_file in [rule_file, nim_file]:
        if not fix_file.exists():
            print(f"Warning: Fix file not found: {fix_file}")
            continue
        with open(fix_file, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split("\t")
                if len(parts) >= 2:
                    original = parts[0]
                    fixed = parts[1]
                    # For NIM fixes, there might be multiple candidates separated by "; "
                    if "; " in fixed:
                        fixed = fixed.split("; ")[0]
                    fixes[original] = fixed
    
    return fixes


def apply_vocab_fixes_to_text(text: str, fixes: dict[str, str]) -> str:
    """Apply vocabulary fixes to text using word-boundary replacement."""
    if not fixes:
        return text
    
    # Sort by length descending to handle longer matches first
    sorted_fixes = sorted(fixes.items(), key=lambda x: -len(x[0]))
    
    result = text
    for original, fixed in sorted_fixes:
        # Use word boundaries for replacement (handle Vietnamese diacritics)
        # \b works for ASCII; for Unicode we need a more careful approach
        pattern = r'(?<!\w)' + re.escape(original) + r'(?!\w)'
        result = re.sub(pattern, fixed, result)
    
    return result


def apply_fixes_to_file(input_path: Path, output_path: Path, fixes: dict[str, str]) -> bool:
    """Apply fixes to a single file."""
    try:
        text = input_path.read_text(encoding="utf-8")
        fixed_text = apply_vocab_fixes_to_text(text, fixes)
        output_path.write_text(fixed_text, encoding="utf-8")
        return True
    except Exception as e:
        print(f"Error processing {input_path.name}: {e}")
        return False


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Apply vocabulary fixes to OCR text files")
    ap.add_argument("--input-dir", type=Path, default=OCR_DIR,
                    help="Input directory with raw OCR text files")
    ap.add_argument("--output-dir", type=Path, default=FIXED_DIR,
                    help="Output directory for fixed text files")
    ap.add_argument("--rule-fixes", type=Path, default=RULE_FIX_FILE,
                    help="Rule-based vocab fixes file")
    ap.add_argument("--nim-fixes", type=Path, default=NIM_FIX_FILE,
                    help="NIM-based vocab fixes file")
    ap.add_argument("--file", help="Process a single file (name only)")
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Load fixes
    print("Loading vocabulary fixes...")
    fixes = load_vocab_fixes(args.rule_fixes, args.nim_fixes)
    print(f"  Loaded {len(fixes)} fixes total")
    
    if args.rule_fixes.exists():
        rule_count = sum(1 for _ in open(args.rule_fixes, encoding="utf-8"))
        print(f"  Rule-based: ~{rule_count} entries")
    if args.nim_fixes.exists():
        nim_count = sum(1 for _ in open(args.nim_fixes, encoding="utf-8"))
        print(f"  NIM-based: ~{nim_count} entries")

    if args.file:
        files = [args.input_dir / args.file]
    else:
        files = sorted(args.input_dir.glob("*.txt"))

    print(f"\nProcessing {len(files)} file(s) from {args.input_dir}...")

    processed = 0
    failed = 0
    for fp in files:
        if not fp.exists():
            print(f"  SKIP (not found): {fp.name}")
            continue
        out_path = args.output_dir / fp.name
        if apply_fixes_to_file(fp, out_path, fixes):
            processed += 1
        else:
            failed += 1

    print(f"\nDone. Processed: {processed}, Failed: {failed}")
    print(f"Output: {args.output_dir}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())