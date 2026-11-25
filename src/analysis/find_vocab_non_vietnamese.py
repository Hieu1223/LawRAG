import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK_DIR = os.path.join(BASE_DIR, "work_dir")
FILTERED_VOCAB_FILE = os.path.join(WORK_DIR, "vocab_filtered.txt")
OUTPUT_FILE = os.path.join(WORK_DIR, "vocab_non_vietnamese_words.txt")

# Vietnamese alphabet with diacritics
VIETNAMESE_CHARS = set(
    "aăâbcdđeêghiklmnoôơpqrstuưvxy"
    "AĂÂBCDĐEÊGHIKLMNOÔƠPQRSTUƯVXY"
    "áàảãạăắằẳẵặâấầẩẫậéèẻẽẹêếềểễệ"
    "íìỉĩịóòỏõọôốồổỗộơớờởỡợúùủũụưứừửữựýỳỷỹỵ"
    "ÁÀẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÉÈẺẼẸÊẾỀỂỄỆ"
    "ÍÌỈĨỊÓÒỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÚÙỦŨỤƯỨỪỬỮỰÝỲỶỸỴ"
    "0123456789"
)

def is_vietnamese_char(ch):
    return ch in VIETNAMESE_CHARS

def main():
    non_vietnamese_words = []
    
    if not os.path.isfile(FILTERED_VOCAB_FILE):
        print(f"File not found: {FILTERED_VOCAB_FILE}")
        return
    
    with open(FILTERED_VOCAB_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            word = line.split("\t")[0]
            
            has_non_viet = False
            for ch in word:
                if not is_vietnamese_char(ch):
                    has_non_viet = True
                    break
            
            if has_non_viet:
                non_vietnamese_words.append(word)
    
    # Write results - just the words, one per line
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for word in sorted(non_vietnamese_words):
            f.write(f"{word}\n")
    
    print(f"Found {len(non_vietnamese_words)} words with non-Vietnamese characters")
    print(f"Saved -> {OUTPUT_FILE}")

if __name__ == "__main__":
    main()