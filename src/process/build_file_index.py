#!/usr/bin/env python
"""
build_file_index.py
───────────────────
Create SQLite index mapping:
  - pdf_file_path → text_file_path (pdf_text and/or ocr_res)
  - html_file_path → pdf_file_path (using case ID matching)
Includes category (hinh_su, dan_su, hon_nhan, kinh_te, hanh_chinh, lao_dong)
"""

import os
import re
import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
WORK_DIR = BASE_DIR / "work_dir"

PAGES_DIR = WORK_DIR / "pages"
PDF_DIR = WORK_DIR / "pdf"
PDF_TEXT_DIR = WORK_DIR / "pdf_text"
OCR_DIR = WORK_DIR / "ocr_res"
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

INVALID_CHARS = '<>:"/\\|?*'

def safe_filename(name: str) -> str:
    name = name.strip()
    for ch in INVALID_CHARS:
        name = name.replace(ch, "_")
    name = " ".join(name.split())
    if not name.lower().endswith(".pdf"):
        name += ".pdf"
    return name

def safe_stem(name: str) -> str:
    return re.sub(r'[^\w\-]', '_', name).lower()

def build_index():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute("DROP TABLE IF EXISTS html_to_pdf")
    cur.execute("DROP TABLE IF EXISTS pdf_to_text")

    cur.execute("""
        CREATE TABLE html_to_pdf (
            html_path TEXT PRIMARY KEY,
            pdf_path TEXT,
            category TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE pdf_to_text (
            pdf_path TEXT PRIMARY KEY,
            pdf_text_path TEXT,
            ocr_path TEXT,
            category TEXT
        )
    """)

    cur.execute("CREATE INDEX IF NOT EXISTS idx_html_cat ON html_to_pdf(category)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_pdf_cat ON pdf_to_text(category)")

    # ── 1. Build PDF lookup by normalized stem ──
    print("Building PDF lookup...")
    pdf_by_stem = {}
    for pdf_file in PDF_DIR.rglob("*.pdf"):
        stem = safe_stem(pdf_file.stem)
        pdf_by_stem[stem] = str(pdf_file.relative_to(WORK_DIR))
    print(f"  Found {len(pdf_by_stem)} PDF files")

    # ── 2. Build text/OCR lookup ──
    print("Building text/OCR lookup...")
    pdf_text_by_stem = {}
    for txt_file in PDF_TEXT_DIR.rglob("*.txt"):
        stem = safe_stem(txt_file.stem)
        pdf_text_by_stem[stem] = str(txt_file.relative_to(WORK_DIR))

    ocr_by_stem = {}
    for txt_file in OCR_DIR.rglob("*.txt"):
        stem = safe_stem(txt_file.stem)
        ocr_by_stem[stem] = str(txt_file.relative_to(WORK_DIR))
    print(f"  Found {len(pdf_text_by_stem)} pdf_text, {len(ocr_by_stem)} ocr_res")

    # ── 3. Populate pdf_to_text (fast) ──
    print("Populating pdf_to_text...")
    pdf_count = 0
    for pdf_rel in pdf_by_stem.values():
        pdf_path = WORK_DIR / pdf_rel
        stem = safe_stem(pdf_path.stem)
        cat_slug = "unknown"

        for cat, slug in CAT_MAP.items():
            if f"/{cat}/" in pdf_rel or pdf_rel.startswith(f"{cat}/"):
                cat_slug = slug
                break

        pdf_text_rel = pdf_text_by_stem.get(stem)
        ocr_rel = ocr_by_stem.get(stem)

        cur.execute(
            "INSERT OR REPLACE INTO pdf_to_text (pdf_path, pdf_text_path, ocr_path, category) VALUES (?, ?, ?, ?)",
            (pdf_rel, pdf_text_rel, ocr_rel, cat_slug)
        )
        pdf_count += 1

    conn.commit()
    print(f"  Done: {pdf_count} PDF→text/OCR mappings")

    # ── 4. html_to_pdf: match by case ID from filename ──
    # HTML files: {case_id}_chi-tiet-ban-an.html
    # PDF files: have various names, but we can try to match by case_id in PDF filename
    print("Building html_to_pdf mapping...")
    
    # Build case_id -> pdf mapping from PDF filenames
    case_id_to_pdf = {}
    for pdf_rel, pdf_stem in [(rel, safe_stem(Path(rel).stem)) for rel in pdf_by_stem.values()]:
        # Extract case IDs from PDF filename (pattern like 2taXXXXXXt1cvn)
        case_ids = re.findall(r'(\d+ta\d+t\d+cvn)', pdf_stem, re.IGNORECASE)
        for cid in case_ids:
            case_id_to_pdf[cid.lower()] = pdf_rel
    
    print(f"  Extracted {len(case_id_to_pdf)} case IDs from PDF filenames")

    # Match HTML files
    html_count = 0
    for cat in CATEGORIES:
        cat_dir = PAGES_DIR / cat
        if not cat_dir.exists():
            continue
        cat_slug = CAT_MAP[cat]
        
        for html_file in cat_dir.rglob("*.html"):
            html_rel = str(html_file.relative_to(WORK_DIR))
            html_stem = safe_stem(html_file.stem)
            
            # Extract case ID from HTML filename
            case_ids = re.findall(r'(\d+ta\d+t\d+cvn)', html_stem, re.IGNORECASE)
            if not case_ids:
                continue
            
            matched = False
            for cid in case_ids:
                if cid.lower() in case_id_to_pdf:
                    pdf_rel = case_id_to_pdf[cid.lower()]
                    cur.execute(
                        "INSERT OR REPLACE INTO html_to_pdf (html_path, pdf_path, category) VALUES (?, ?, ?)",
                        (html_rel, pdf_rel, cat_slug)
                    )
                    html_count += 1
                    matched = True
                    break
            
            if not matched:
                # Record HTML even without PDF match
                cur.execute(
                    "INSERT OR REPLACE INTO html_to_pdf (html_path, pdf_path, category) VALUES (?, ?, ?)",
                    (html_rel, None, cat_slug)
                )
                html_count += 1

    conn.commit()
    conn.close()

    print(f"Indexed {html_count} HTML entries")
    print(f"Indexed {pdf_count} PDF→text/OCR mappings")
    print(f"Database: {DB_PATH}")


if __name__ == "__main__":
    import re
    build_index()