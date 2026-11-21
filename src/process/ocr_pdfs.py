import os
import json
import time
import io
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK_DIR = os.path.join(BASE_DIR, "work_dir")
PDF_DIR = os.path.join(WORK_DIR, "pdf")
OCR_DIR = os.path.join(WORK_DIR, "ocr_res")
KEYS_FILE = os.path.join(BASE_DIR, "env", "nim.txt")

INVOKE_URL = "https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-parse/parse"
MAX_WORKERS = 5

os.makedirs(OCR_DIR, exist_ok=True)


class KeyManager:
    """Holds NIM keys and hands them out round-robin in a thread-safe way."""

    def __init__(self, keys):
        if not keys:
            raise ValueError("No API keys provided")
        self._keys = list(keys)
        self._lock = threading.Lock()
        self._index = 0

    def next_key(self):
        with self._lock:
            key = self._keys[self._index % len(self._keys)]
            self._index += 1
            return key


def load_keys():
    with open(KEYS_FILE, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def pdf_to_images(path):
    try:
        import fitz
        doc = fitz.open(path)
        images = []
        for page in doc:
            pix = page.get_pixmap(dpi=300)
            images.append(pix.tobytes("jpeg"))
        doc.close()
        return images
    except ImportError:
        from pdf2image import convert_from_path
        pages = convert_from_path(path, dpi=300)
        images = []
        for p in pages:
            buf = io.BytesIO()
            p.save(buf, format="JPEG")
            images.append(buf.getvalue())
        return images


def ocr_image(image_bytes, key):
    headers = {"Authorization": f"Bearer {key}", "Accept": "application/json"}
    files = {
        "document": ("page.jpg", image_bytes, "image/jpeg"),
        "options": (None, json.dumps({"decoding": {"max_output_tokens": 1024}}), "application/json"),
    }
    resp = requests.post(INVOKE_URL, headers=headers, files=files, timeout=300)
    resp.raise_for_status()
    result = resp.json()
    return result.get("content", json.dumps(result, ensure_ascii=False))


def process_pdf(name, key_manager):
    src = os.path.join(PDF_DIR, name)
    out = os.path.join(OCR_DIR, os.path.splitext(name)[0] + ".txt")
    if os.path.exists(out):
        print(f"skip {name}")
        return
    try:
        images = pdf_to_images(src)
    except Exception as e:
        print(f"render fail {name}: {e}")
        return
    texts = [None] * len(images)

    def do_page(i, img):
        for attempt in range(5):
            key = key_manager.next_key()
            try:
                text = ocr_image(img, key)
                print(f"  {name} page {i+1}/{len(images)} OK")
                return i, f"--- Page {i+1} ---\n{text}"
            except Exception as e:
                print(f"  {name} page {i+1} fail: {e}")
                time.sleep(2)
        return i, f"--- Page {i+1} ---\nFAILED"

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = [ex.submit(do_page, i, img) for i, img in enumerate(images)]
        for fut in as_completed(futures):
            i, text = fut.result()
            texts[i] = text

    with open(out, "w", encoding="utf-8") as f:
        f.write("\n\n".join(t for t in texts if t))
    print(f"OK {name} ({len(images)} pages)")


def main():
    key_manager = KeyManager(load_keys())
    pdfs = sorted(n for n in os.listdir(PDF_DIR) if n.lower().endswith(".pdf"))
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = [ex.submit(process_pdf, name, key_manager) for name in pdfs]
        for fut in as_completed(futures):
            fut.result()


if __name__ == "__main__":
    main()