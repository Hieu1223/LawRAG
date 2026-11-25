import os
import glob
from collections import Counter

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK_DIR = os.path.join(BASE_DIR, "work_dir")
OCR_DIR = os.path.join(WORK_DIR, "ocr_res")
PDF_TEXT_DIR = os.path.join(WORK_DIR, "pdf_text")
VOCAB_FILE = os.path.join(WORK_DIR, "vocab.txt")

# Vietnamese word segmentation using pyvi or simple regex
try:
    from pyvi import ViTokenizer
    HAS_PYVI = True
except ImportError:
    HAS_PYVI = False
    import re

def tokenize(text):
    if HAS_PYVI:
        return ViTokenizer.tokenize(text).split()
    else:
        # Simple fallback: split on whitespace and punctuation
        return re.findall(r'\b\w+\b', text.lower())

def main():
    vocab = Counter()
    
    # Process OCR files
    for txt_path in glob.glob(os.path.join(OCR_DIR, "*.txt")):
        try:
            with open(txt_path, encoding="utf-8", errors="ignore") as f:
                text = f.read()
            tokens = tokenize(text)
            vocab.update(tokens)
        except Exception as e:
            print(f"Error processing {txt_path}: {e}")
    
    # Process PDF text files
    for txt_path in glob.glob(os.path.join(PDF_TEXT_DIR, "*.txt")):
        try:
            with open(txt_path, encoding="utf-8", errors="ignore") as f:
                text = f.read()
            tokens = tokenize(text)
            vocab.update(tokens)
        except Exception as e:
            print(f"Error processing {txt_path}: {e}")
    
    # Write vocab sorted by frequency
    with open(VOCAB_FILE, "w", encoding="utf-8") as f:
        for word, count in vocab.most_common():
            f.write(f"{word}\t{count}\n")
    
    print(f"Vocabulary size: {len(vocab)}")
    print(f"Saved -> {VOCAB_FILE}")

if __name__ == "__main__":
    main()