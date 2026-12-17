#!/usr/bin/env python
"""
parse_html_pdf_links.py
───────────────────────
Parse HTML files for PDF links and populate html_to_pdf mapping.
"""

import os
import re
import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
WORK_DIR = BASE_DIR / "work_dir"

PAGES_DIR = WORK_DIR / "pages"
PDF_DIR = WORK_DIR / "pdf"
DB_PATH = WORK_DIR / "file_index.sqlite"

CATEGORIES = ["Dan_Su", "Hanh_Chinh", "Hinh_Su", "Hon_Nhan", "Kinh_Te", "Lao_Dong"]

CAT_MAP = {
    "Dan_Su": "dan_su",
    "Hanh_Chinh": "hanh_chinh",
    "Hinh_Su": "hinh_su",
    "Hon_Nhan": "hon_nhan",
    "Kinh_Te": "kinh_te",
    "Lao_Dong": "lao_dong",
}

BASE_URL = "https://congbobanan.toaan.gov.vn"
INVALID_CHARS = '<>:"/\\|?*'

PDF_HREF_RE = re.compile(r'href\s*=\s*["\']([^"\']*\.pdf[^"\']*)["\']', re.IGNORECASE)

def safe_filename(name: str) -> str:
    name = name.strip()
    for ch in INVALID_CHARS:
        name = name.replace(ch, "_")
    name = " ".join(name.split())
    if not name.lower().endswith(".pdf"):
        name += ".pdf"
    return name

def pdf_url_to_local_path(pdf_url: str) -> str:
    if pdf_url.startswith("http"):
        pdf_url = pdf_url.replace(BASE_URL, "").replace(BASE_URL.replace("https://", "http://"), "")
    basename = os.path.basename(pdf_url.split("?")[0])
    filename = safe_filename(basename)
    return str(PDF_DIR / filename)

def safe_stem(name: str) -> str:
    return re.sub(r'[^\w\-]', '_', name).lower()

def parse_html_pdf_links():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    # Recreate html_to_pdf table with pdf_url column
    cur.execute("DROP TABLE IF EXISTS html_to_pdf")
    cur.execute("""
        CREATE TABLE html_to_pdf (
            html_path TEXT PRIMARY KEY,
            pdf_path TEXT,
            pdf_url TEXT,
            category TEXT
        )
    """)
    conn.commit()

    # Build PDF lookup by normalized stem
    print("Building PDF lookup...")
    pdf_by_stem = {}
    for pdf_file in PDF_DIR.rglob("*.pdf"):
        stem = safe_stem(pdf_file.stem)
        pdf_by_stem[stem] = str(pdf_file.relative_to(WORK_DIR))
    print(f"  Found {len(pdf_by_stem)} PDF files")

    # Collect all HTML files
    html_files = []
    for cat in CATEGORIES:
        cat_dir = PAGES_DIR / cat
        if not cat_dir.exists():
            continue
        html_files.extend(cat_dir.rglob("*.html"))
    
    print(f"Processing {len(html_files)} HTML files...")

    batch = []
    matched = 0
    total_links = 0
    
    for i, html_file in enumerate(html_files):
        if i % 2000 == 0 and i > 0:
            print(f"  Processed {i}/{len(html_files)}... (matched {matched})")
            if batch:
                cur.executemany(
                    "INSERT OR REPLACE INTO html_to_pdf (html_path, pdf_path, pdf_url, category) VALUES (?, ?, ?, ?)",
                    batch
                )
                conn.commit()
                batch = []
        
        # Determine category from path
        try:
            cat_part = html_file.relative_to(PAGES_DIR).parts[0]
        except (ValueError, IndexError):
            cat_part = "unknown"
        cat_slug = CAT_MAP.get(cat_part, "unknown")
        
        html_rel = str(html_file.relative_to(WORK_DIR))
        
        try:
            html = html_file.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        
        # Extract ALL PDF hrefs from HTML
        pdf_urls = PDF_HREF_RE.findall(html)
        if not pdf_urls:
            continue
        
        total_links += len(pdf_urls)
        
        # For each PDF link, find matching local PDF
        for href in pdf_urls:
            expected_pdf_path = pdf_url_to_local_path(href)
            expected_pdf_rel = os.path.relpath(expected_pdf_path, WORK_DIR)
            
            pdf_stem = safe_stem(Path(expected_pdf_path).stem)
            actual_pdf_rel = pdf_by_stem.get(pdf_stem)
            
            if actual_pdf_rel:
                pdf_path = actual_pdf_rel
                matched += 1
            else:
                pdf_path = expected_pdf_rel
            
            batch.append((html_rel, pdf_path, href, cat_slug))
    if batch:
        cur.executemany(
            "INSERT OR REPLACE INTO html_to_pdf (html_path, pdf_path, pdf_url, category) VALUES (?, ?, ?, ?)",
            batch
        )
        conn.commit()

    conn.close()
    print(f"Done. Extracted {total_links} PDF links from HTML, matched {matched} to local PDFs")
    print(f"Database: {DB_PATH}")


if __name__ == "__main__":
    import os
    parse_html_pdf_links()