# GR2 Project Status Report (Original Codebase)

**Goal:** Turn PDF legal documents into structured JSON data for legal case result prediction.

**Date:** 2026-11-25

---

## Executive Summary

The project has built a **complete end-to-end pipeline** for crawling, downloading, OCR'ing, and preprocessing Vietnamese legal case documents from the Supreme People's Court website (congbobanan.toaan.gov.vn). The pipeline processes 6 legal categories and includes sophisticated OCR error correction for Vietnamese text.

**Current State:** Pipeline is operational through OCR and vocabulary filtering. The final step — **structured JSON extraction from cleaned text** — remains to be implemented.

---

## Pipeline Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌──────────────────┐    ┌──────────────────┐
│  CRAWL          │───▶│  FETCH PAGES     │───▶│  EXTRACT PDF     │───▶│  DOWNLOAD PDFs   │
│  crawl_links.py │    │  fetch_pages.py  │    │  extract_pdf_    │    │  download_pdfs.py│
│                 │    │                  │    │  links.py        │    │                  │
└─────────────────┘    └──────────────────┘    └──────────────────┘    └──────────────────┘
                                                                          │
                                                                          ▼
┌─────────────────┐    ┌──────────────────┐    ┌──────────────────┐    ┌──────────────────┐
│  EXTRACT TEXT   │◀───│  OCR (NVIDIA     │◀───│  RENDER PDF      │◀───│                  │
│  extract_pdf_   │    │  Nemotron-3.5)   │    │  to Images       │    │                  │
│  text.py        │    │  ocr_pdfs.py     │    │  (PyMuPDF)       │    │                  │
└─────────────────┘    └──────────────────┘    └──────────────────┘    └──────────────────┘
         │
         ▼
┌─────────────────┐    ┌──────────────────┐    ┌──────────────────┐    ┌──────────────────┐
│  BUILD VOCAB    │───▶│  FILTER VOCAB    │───▶│  FIX VOCAB       │───▶│  NIM FIX (LLM)   │
│  build_vocab.py │    │  filter_vocab.py │    │  fix_vocab.py    │    │  fix_vocab_nim.py│
└─────────────────┘    └──────────────────┘    └──────────────────┘    └──────────────────┘
         │                                                                    │
         ▼                                                                    ▼
┌─────────────────┐                                              ┌──────────────────┐
│  ANALYSIS       │                                              │  STRUCTURED JSON │
│  (various)      │                                              │  EXTRACTION      │
└─────────────────┘                                              │  (NOT IMPLEMENTED)│
                                                                  └──────────────────┘
```

---

## Existing Components (Original Codebase)

### 1. Web Crawling (`src/crawl/`)
| Script | Purpose | Status |
|--------|---------|--------|
| `crawl_links.py` | Paginated POST crawling of 6 legal categories from the court website. Handles ASP.NET ViewState/EventValidation, resumable with checkpointing. | ✅ Complete |
| `fetch_pages.py` | Fetches HTML detail pages for each case link. | ✅ Complete |
| `extract_pdf_links.py` | Parses HTML pages to extract PDF download URLs. | ✅ Complete |
| `download_pdfs.py` | Downloads PDFs with resume support, safe filename handling. | ✅ Complete |

**Categories:** Hình Sự, Dân Sự, Hôn Nhân, Kinh Tế, Hành Chính, Lao Động
**Target:** ~2000 links/category, up to 100 pages/category

### 2. Text Extraction (`src/process/`)
| Script | Purpose | Status |
|--------|---------|--------|
| `extract_pdf_text.py` | Uses PyMuPDF (fitz) or pypdf fallback to extract text from PDFs. | ✅ Complete |
| `ocr_pdfs.py` | **NVIDIA Nemotron-3.5-Parse** API for OCR. Renders PDF→images (300 DPI), parallel processing with API key rotation. Saves per-page text. | ✅ Complete |

### 3. Vocabulary Building & Cleaning (`src/process/`)
| Script | Purpose | Status |
|--------|---------|--------|
| `build_vocab.py` | Tokenizes all extracted text (OCR + PDF text) using `pyvi.ViTokenizer` (Vietnamese tokenizer) or regex fallback. Outputs `vocab.txt` with frequency counts. | ✅ Complete |
| `filter_vocab.py` | Filters vocab against 10 dictionary files + legal abbreviations. Removes known words, keeps OCR errors/unknown terms. Outputs `vocab_filtered.txt`. | ✅ Complete |
| `fix_vocab.py` | Rule-based OCR correction using 3 confusion maps: (1) general OCR confusions, (2) Vietnamese diacritic confusions, (3) corrupted Unicode chars. Generates candidates and validates against dictionary. | ✅ Complete |
| `fix_vocab_nim.py` | **LLM-based correction** using NVIDIA Nemotron-3-Nano via chat completions API. Batches unknown terms, prompts for JSON fixes. Complements rule-based fixer. | ✅ Complete |

### 4. Analysis & Quality Control (`src/analysis/`)
| Script | Purpose | Status |
|--------|---------|--------|
| `find_non_vietnamese_chars.py` | Scans all extracted text for non-Vietnamese Unicode characters. Produces char map with contexts. | ✅ Complete |
| `find_vocab_non_vietnamese.py` | Filters vocab for words containing non-Vietnamese characters. | ✅ Complete |
| `count_noi_dung_vu_an.py` | Counts occurrences of "NỘI DUNG VỤ ÁN" (case content header) patterns across corpus. Handles 56 OCR variants. Identifies files missing this section. | ✅ Complete |
| `filter_hinh_su.py` | Filters files containing "hình sự" (criminal) keyword. | ✅ Complete |
| `plot_text_lengths.py` | Visualizes text length distributions. | ✅ Complete |

### 5. Reference Data (`data/`)
| File | Size | Purpose |
|------|------|---------|
| `tudien.txt` | 334K | Vietnamese dictionary |
| `words.txt` | 4.8M | Large word list |
| `luatvietnam_terms.txt` | 198K | Legal terms from luatvietnam.vn |
| `abbreviation.txt`, `acronyms.txt` | Small | Legal abbreviations |
| `doanhnghiep.txt`, `facility.txt` | Small | Domain entities |
| `names.txt` | 1.2K | Person names |
| `english_words.txt`, `scientificx.txt` | Small | Non-Vietnamese filtering |
| `meaningful_words.txt` | 964 bytes | Curated meaningful words |
| `corrupted_char_map.txt` | 3.7K | Unicode corruption mappings |

---

## Work Directory Structure (Generated)

```
work_dir/
├── links/                    # Crawled links per category
│   ├── Hinh_Su/
│   ├── Dan_Su/
│   └── ...
├── payloads/                 # POST payloads for resume
├── pages/                    # Fetched HTML pages per category
├── pdf/                      # Downloaded PDF files
├── pdf_text/                 # PyMuPDF extracted text
├── ocr_res/                  # NVIDIA OCR results (per-page)
├── vocab.txt                 # Full vocabulary with counts
├── vocab_filtered.txt        # Unknown/filtered vocabulary
├── fix_vocab/
│   ├── vocab_fixes.txt       # Rule-based corrections
│   └── vocab_nim_fixes.txt   # LLM-based corrections
├── hinh_su_files.txt         # Criminal case file list
├── non_vietnamese_chars.txt  # Unicode corruption analysis
└── vocab_non_vietnamese_words.txt
```

---

## Key Technical Achievements

1. **Resumable Crawling** - Checkpointing via ViewState/EventValidation payloads survives interruptions
2. **Multi-source Text Extraction** - Both native PDF text (PyMuPDF) and OCR (NVIDIA Nemotron) for scanned PDFs
3. **Vietnamese-aware Tokenization** - Uses `pyvi.ViTokenizer` for proper word segmentation
4. **Comprehensive Dictionary Coverage** - 10 reference files covering general, legal, domain-specific vocabulary
5. **OCR Error Taxonomy** - 3-layer confusion system: general OCR, Vietnamese diacritics, Unicode corruption
6. **Hybrid Correction** - Rule-based (fast, deterministic) + LLM-based (context-aware) correction
7. **Pattern Analysis** - 56 OCR variants of "NỘI DUNG VỤ ÁN" identified for section detection

---

## What Remains (Missing - NOT IMPLEMENTED)

### Critical Path: Structured JSON Extraction

| Task | Description | Status |
|------|-------------|--------|
| **Section Segmentation** | Split cleaned text into logical sections: Case ID, Court, Date, Judges, Parties, NỘI DUNG VỤ ÁN, TÓM TẮT, QUYẾT ĐỊNH, LÝ DO, KẾT LUẬN | ❌ NOT IMPLEMENTED |
| **Entity Extraction** | Extract structured fields: case number, court level, judges, plaintiffs/defendants, legal articles cited, outcome | ❌ NOT IMPLEMENTED |
| **Label Extraction** | For prediction task: extract case outcome (win/lose/partial), compensation amount, prison sentence, etc. | ❌ NOT IMPLEMENTED |
| **JSON Schema Definition** | Define canonical JSON schema for all case types (criminal, civil, family, admin, labor, economic) | ❌ NOT IMPLEMENTED |
| **Validation Pipeline** | Schema validation, required field checks, data quality metrics | ❌ NOT IMPLEMENTED |
| **Training Dataset Assembly** | Combine structured JSON into train/val/test splits for ML | ❌ NOT IMPLEMENTED |

### Supporting Tasks

| Task | Description | Status |
|------|-------------|--------|
| **Apply Vocab Fixes** | Apply `vocab_fixes.txt` + `vocab_nim_fixes.txt` to OCR text before segmentation | ❌ NOT IMPLEMENTED |
| **Text Normalization** | Normalize Unicode (NFC), fix remaining OCR artifacts, standardize legal citations | ❌ NOT IMPLEMENTED |
| **Cross-category Schema** | Handle differences between Hình Sự, Dân Sự, Hôn Nhân, etc. | ❌ NOT IMPLEMENTED |

---

## Commands to Run Existing Pipeline

```bash
# 1. Crawl links (resumable)
python src/crawl/crawl_links.py

# 2. Fetch HTML pages
python src/crawl/fetch_pages.py

# 3. Extract PDF links from pages
python src/crawl/extract_pdf_links.py

# 4. Download PDFs
python src/crawl/download_pdfs.py

# 5. Extract text from PDFs (PyMuPDF)
python src/process/extract_pdf_text.py

# 6. OCR PDFs (NVIDIA API - requires env/nim.txt with keys)
python src/process/ocr_pdfs.py

# 7. Build vocabulary
python src/process/build_vocab.py

# 8. Filter vocabulary
python src/process/filter_vocab.py

# 9. Rule-based vocab fixes
python src/process/fix_vocab.py

# 10. LLM-based vocab fixes (requires env/nim.txt)
python src/process/fix_vocab_nim.py

# Analysis
python src/analysis/count_noi_dung_vu_an.py --category hinh_su
```

---

## Data Quality Notes

- **OCR Quality:** NVIDIA Nemotron-3.5-Parse is strong but produces errors on legal terminology, diacritics, and table structures
- **Vocab Coverage:** ~10K unknown terms in `vocab_filtered.txt` after dictionary filtering — rule-based + LLM fixes address ~60-70%
- **Section Detection:** "NỘI DUNG VỤ ÁN" appears in ~80% of criminal cases (per analysis); other categories may use different headers
- **PDF Variability:** Mix of born-digital (extractable text) and scanned (OCR required) PDFs

---

## Conclusion

The **data acquisition and preprocessing pipeline is production-ready**. The remaining work is **domain-specific NLP/IE** to convert cleaned text into structured JSON suitable for legal outcome prediction. The vocabulary analysis and section pattern detection provide strong foundations for the extraction step.