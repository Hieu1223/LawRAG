import os
import glob
import argparse
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK_DIR = os.path.join(BASE_DIR, "work_dir")
PDF_TEXT_DIR = os.path.join(WORK_DIR, "pdf_text")

CATEGORY_FILES = {
    "hinh_su": os.path.join(WORK_DIR, "hinh_su_files.txt"),
}

PATTERNS = [
    # --- Direct "case content" indicators (NỘI DUNG VỤ ÁN family) ---
    "NỘI DUNG VỤ ÁN:",
    "NỘI DUNG VỤ ÁN",
    "NỘI DUNG VỤÁN:",
    "NỘI DUNG VỤÁN",
    "NỘI DUNG VỤ ÁN:",
    "NỘI DUNG VỤ ÁN",
    "NỘI DUNG VỤ ÁN",
    "NỘI DUNG VỤ ÁN:",
    "NỘI DUNG VỤ ÁN:",
    "NỘI DUNG V ÁN",
    "NỘI DUNG V ÁN:",
    "NỘI DUNG VỤ ÁN:",
    "NỘI DUNG VỤ ÁN:",
    "NÔI DUNG VỤ ÁN",
    "NÔI DUNG VỤ ÁN:",
    "NÔêI DUNG VỤ ÁN",
    "NÔôI DUNG VỤ ÁN",
    "NỘI DNG VỤ ÁN:",
    "NỘI DNG VỤ ÁN",
    "NỘI D NG V ÁN",
    "NỘI D NG V ÁN:",
    "NỘI D NG V N",
    "NỘI D NG VỤ ÁN:",
    "NỘI DUNG V N",
    "NỘI DUNG VỤ N",
    "NỘI DUNG VỤ",
    "NỘI DUNG VỤ ÁN :",
    "NỘI DUNG VỤ ÁN:[",
    "NỘI DUNG VỤ ÁN: }",
    "NỘI DUNG VỤ ÁN NHƯ SAU :",
    "NỘI DUNG VỤ ÁN THEO BẢN ÁN SƠ THẨM:",
    "NỘI DUNG VU ÁN:",
    "NỘI UNG VỤ N:",
    "NỘI UNG V N",
    "NỘI UNG V N:",
    "NỘI DƯNG VỤ ÁN:",
    "NOI DUNG VU ÁN:",
    "NOI DUNGVUAN",
    "N DUNG VỤ ÁN",
    "N I DUNG VỤ ÁN:",

    # --- Other NỘI DUNG ... procedural-section headings ---
    "NỘI DUNG",
    "NỘI DUNG CỦA VỤ ÁN:",
    "NỘI DUNG VỤ KIỆN",
    "NỘI DUNG VỤ TRANH CHẤP",
    "NỘI DUNG VIỆC DÂN SỰ:",
    "NỘI DUNG VIỆC DÂN SỰ",
    "NỘI DUNG VIỆC HÔN NHÂN VÀ GIA ĐÌNH:",
    "NỘI DUNG VIỆC YÊU CẦU:",
    "NỘI DUNG YÊU CẦU VÀ CĂN CỨ YÊU CẦU HỦY PHÁN",
    "NỘI DUNG YÊU CẦU VÀ CĂN CỨ YÊU CẦU HỦY",
]


def safe_print(text: str):
    """Print text handling encoding issues on Windows."""
    try:
        print(text)
    except UnicodeEncodeError:
        sys.stdout.buffer.write((text + "\n").encode("utf-8", errors="replace"))


def load_category_files(category: str) -> set:
    """Load list of files for a given category."""
    if category not in CATEGORY_FILES:
        raise ValueError(f"Unknown category: {category}. Available: {list(CATEGORY_FILES.keys())}")
    
    cat_file = CATEGORY_FILES[category]
    if not os.path.exists(cat_file):
        raise FileNotFoundError(f"Category file not found: {cat_file}")
    
    with open(cat_file, encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


def main():
    parser = argparse.ArgumentParser(description="Count NỘI DUNG VỤ ÁN patterns in PDF text files")
    parser.add_argument(
        "--category", "-c",
        choices=list(CATEGORY_FILES.keys()),
        help="Filter files by category (e.g., hinh_su)"
    )
    args = parser.parse_args()

    # Get list of files to process
    if args.category:
        allowed_files = load_category_files(args.category)
        safe_print(f"Filtering by category: {args.category} ({len(allowed_files)} files)")
    else:
        allowed_files = None
        safe_print("Processing all files")

    # Total occurrences per pattern across the whole corpus
    total_counts = {p: 0 for p in PATTERNS}

    # Files that contain at least one pattern, with their per-file counts
    file_counts = []  # list of (filename, {pattern: count})

    for txt_path in glob.glob(os.path.join(PDF_TEXT_DIR, "*.txt")):
        name = os.path.basename(txt_path)
        
        # Skip if not in allowed files
        if allowed_files is not None and name not in allowed_files:
            continue
        
        try:
            with open(txt_path, encoding="utf-8", errors="ignore") as f:
                content = f.read()

            per_file = {}
            for p in PATTERNS:
                c = content.count(p)
                if c:
                    per_file[p] = c
                    total_counts[p] += c

            if per_file:
                file_counts.append((name, per_file))
        except Exception as e:
            safe_print(f"Error reading {name}: {e}")

    # ---- Report ----
    safe_print("=" * 70)
    cat_str = f" ({args.category})" if args.category else ""
    safe_print(f"TOTAL OCCURRENCES PER PATTERN (whole corpus{cat_str})")
    safe_print("=" * 70)
    grand_total = 0
    for p in PATTERNS:
        c = total_counts[p]
        grand_total += c
        safe_print(f"{c:8d}  {p!r}")
    safe_print("-" * 70)
    safe_print(f"{grand_total:8d}  GRAND TOTAL")
    safe_print("")

    safe_print("=" * 70)
    safe_print(f"PER-FILE COUNTS ({len(file_counts)} files with at least one match)")
    safe_print("=" * 70)

    # ---- Files with zero matches ----
    if allowed_files is not None:
        matched_files = {name for name, _ in file_counts}
        no_match = sorted(allowed_files - matched_files)
    else:
        all_files = {
            os.path.basename(p)
            for p in glob.glob(os.path.join(PDF_TEXT_DIR, "*.txt"))
        }
        matched_files = {name for name, _ in file_counts}
        no_match = sorted(all_files - matched_files)

    safe_print("")
    safe_print("=" * 70)
    safe_print(f"FILES WITH NO MATCH ({len(no_match)} total) \u2014 showing up to 10")
    safe_print("=" * 70)
    for name in no_match[:10]:
        safe_print(name)

if __name__ == "__main__":
    main()