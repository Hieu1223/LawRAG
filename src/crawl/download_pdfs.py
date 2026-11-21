import os
import time
import requests
from urllib.parse import urljoin

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK_DIR = os.path.join(BASE_DIR, "work_dir")
PDF_LINKS_FILE = os.path.join(WORK_DIR, "pdf_links.txt")
PDF_DIR = os.path.join(WORK_DIR, "pdf")
os.makedirs(PDF_DIR, exist_ok=True)

BASE_URL = "https://congbobanan.toaan.gov.vn"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "application/pdf,*/*",
    "Accept-Language": "vi-VN,vi;q=0.9,en-US;q=0.8,en;q=0.7",
}

INVALID_CHARS = '<>:"/\\|?*'

def safe_filename(name):
    name = name.strip()
    for ch in INVALID_CHARS:
        name = name.replace(ch, "_")
    name = " ".join(name.split())
    if not name.lower().endswith(".pdf"):
        name += ".pdf"
    return name

def target_path(path):
    filename = safe_filename(os.path.basename(path.split("?")[0]))
    return os.path.join(PDF_DIR, filename)

def gather_undownloaded(links):
    """Return links that are not already fully downloaded to their target path."""
    pending = []
    for path in links:
        out_path = target_path(path)
        if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            continue
        pending.append(path)
    return pending

def download(session, path):
    url = path if path.startswith("http") else urljoin(BASE_URL + "/", path.lstrip("/"))
    out_path = target_path(path)
    resp = session.get(url, verify=False, timeout=60, stream=True)
    resp.raise_for_status()
    with open(out_path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
    return out_path, os.path.getsize(out_path)

def main():
    if not os.path.exists(PDF_LINKS_FILE):
        print(f"PDF links file not found: {PDF_LINKS_FILE}. Run extract_pdf_links.py first.")
        return

    with open(PDF_LINKS_FILE, encoding="utf-8") as f:
        links = [line.strip() for line in f if line.strip()]

    pending = gather_undownloaded(links)
    print(f"Gathered {len(pending)} undownloaded/failed URLs out of {len(links)} total.")

    session = requests.Session()
    session.headers.update(HEADERS)

    ok = 0
    failed = 0
    for i, path in enumerate(pending, 1):
        print(f"[{i}/{len(pending)}] downloading: {os.path.basename(path.split('?')[0])}", end=" ")
        try:
            out_path, size = download(session, path)
            print(f"OK ({size} bytes)")
            ok += 1
        except Exception as e:
            print(f"FAILED: {e}")
            failed += 1
            out_path = target_path(path)
            try:
                if os.path.exists(out_path):
                    os.remove(out_path)
            except OSError:
                pass
        time.sleep(0.5)

    print(f"\nDone. Success: {ok}, Failed: {failed}, Total: {len(pending)}")
    print(f"Saved to: {PDF_DIR}")

if __name__ == "__main__":
    main()