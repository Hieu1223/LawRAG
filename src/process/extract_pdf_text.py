import os
import io

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK_DIR = os.path.join(BASE_DIR, "work_dir")
PDF_DIR = os.path.join(WORK_DIR, "pdf")
TEXT_DIR = os.path.join(WORK_DIR, "pdf_text")
os.makedirs(TEXT_DIR, exist_ok=True)

def extract_text(path):
    try:
        import fitz
        doc = fitz.open(path)
        texts = []
        for page in doc:
            texts.append(page.get_text())
        doc.close()
        return "\n".join(texts)
    except ImportError:
        from pypdf import PdfReader
        reader = PdfReader(path)
        return "\n".join(p.extract_text() or "" for p in reader.pages)

def main():
    for name in sorted(os.listdir(PDF_DIR)):
        if not name.lower().endswith(".pdf"):
            continue
        src = os.path.join(PDF_DIR, name)
        out = os.path.join(TEXT_DIR, os.path.splitext(name)[0] + ".txt")
        if os.path.exists(out):
            print(f"skip {name}")
            continue
        try:
            text = extract_text(src)
            with open(out, "w", encoding="utf-8") as f:
                f.write(text)
            print(f"OK {name}")
        except Exception as e:
            print(f"FAIL {name}: {e}")

if __name__ == "__main__":
    main()