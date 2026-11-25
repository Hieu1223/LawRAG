import os
import glob
import re

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK_DIR = os.path.join(BASE_DIR, "work_dir")
PDF_TEXT_DIR = os.path.join(WORK_DIR, "pdf_text")
OUTPUT_FILE = os.path.join(WORK_DIR, "non_vietnamese_chars.txt")

# Vietnamese alphabet with diacritics
VIETNAMESE_CHARS = set(
    "aăâbcdđeêghiklmnoôơpqrstuưvxy"
    "AĂÂBCDĐEÊGHIKLMNOÔƠPQRSTUƯVXY"
    "áàảãạăắằẳẵặâấầẩẫậéèẻẽẹêếềểễệ"
    "íìỉĩịóòỏõọôốồổỗộơớờởỡợúùủũụưứừửữựýỳỷỹỵ"
    "ÁÀẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÉÈẺẼẸÊẾỀỂỄỆ"
    "ÍÌỈĨỊÓÒỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÚÙỦŨỤƯỨỪỬỮỰÝỲỶỸỴ"
    "0123456789"
    " ,.!?;:()[]{}\"'/-_=+@#$%^&*|\\<>`~"
    "\n\r\t "
)

def is_vietnamese_char(ch):
    return ch in VIETNAMESE_CHARS

def main():
    non_vietnamese = {}  # char -> set of (filename, context)
    
    for txt_path in glob.glob(os.path.join(PDF_TEXT_DIR, "*.txt")):
        name = os.path.basename(txt_path)
        try:
            with open(txt_path, encoding="utf-8", errors="ignore") as f:
                content = f.read()
        except Exception:
            continue
        
        for i, ch in enumerate(content):
            if not is_vietnamese_char(ch):
                # Get context
                start = max(0, i - 20)
                end = min(len(content), i + 21)
                context = content[start:end].replace('\n', ' ')
                if ch not in non_vietnamese:
                    non_vietnamese[ch] = set()
                non_vietnamese[ch].add((name, context))
    
    # Write results
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for ch in sorted(non_vietnamese.keys(), key=lambda x: -len(non_vietnamese[x])):
            f.write(f"Char: {ch} (U+{ord(ch):04X}) - Found in {len(non_vietnamese[ch])} files\n")
            for filename, context in list(non_vietnamese[ch])[:10]:
                f.write(f"  {filename}: ...{context}...\n")
            if len(non_vietnamese[ch]) > 10:
                f.write(f"  ... and {len(non_vietnamese[ch]) - 10} more\n")
            f.write("\n")
    
    print(f"Found {len(non_vietnamese)} unique non-Vietnamese characters")
    print(f"Saved -> {OUTPUT_FILE}")

if __name__ == "__main__":
    main()