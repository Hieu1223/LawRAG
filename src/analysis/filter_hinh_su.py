import os
import glob
import re

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK_DIR = os.path.join(BASE_DIR, "work_dir")
PDF_TEXT_DIR = os.path.join(WORK_DIR, "pdf_text")
OUTPUT_FILE = os.path.join(WORK_DIR, "hinh_su_files.txt")


def main():
    pattern = re.compile(r"hình\s+sự", re.IGNORECASE)
    matches = []

    for txt_path in glob.glob(os.path.join(PDF_TEXT_DIR, "*.txt")):
        name = os.path.basename(txt_path)
        try:
            with open(txt_path, encoding="utf-8", errors="ignore") as f:
                content = f.read()
            if pattern.search(content):
                matches.append(name)
        except Exception as e:
            print(f"Error reading {name}: {e}")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for m in sorted(matches):
            f.write(m + "\n")

    print(f"Found {len(matches)} files containing the search term")
    print(f"Saved -> {OUTPUT_FILE}")


if __name__ == "__main__":
    main()