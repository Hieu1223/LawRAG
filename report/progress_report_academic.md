# GR2: Vietnamese Legal Case Outcome Prediction
## Progress Report

**Date:** 2026-11-25

---

## 1. Abstract

### Goal
Build a model to predict court case outcomes: conviction/acquittal, sentence length, fine amount, compensation amount.

### Current State
**Only data collection and OCR are complete.** The pipeline stops at raw OCR text. No correction, no parsing, no extraction, no structured dataset, no model.

### Blocker
~20,000 terms in `vocab_filtered.txt` are OCR-corrupted (diacritic errors, character substitutions: 0/O, 1/I/l, 5/S, 8/B, ă/â, đ/d, tone marks). Examples: "quy3t"→"quyết", "nhan"→"nhân", "toa"→"tòa", "khoan"→"khoản". Until these are fixed, downstream parsing will fail.

### Next Step
Fix the OCR text using rule-based + LLM vocabulary correction, then build the parsing pipeline.

---

## 2. Progress to Date

### Done: Data Acquisition & OCR
| Component | Output |
|-----------|--------|
| Crawl case links  | ~12K case URLs across 6 categories |
| Fetch HTML pages  | ~12K HTML files |
| Extract PDF links  | ~12K PDF URLs |
| Download PDFs | ~12K PDFs |
| Extract text on pdfs with text data | ~7K TXTs  |
| OCR the remaining pdfs | ~5K TXTs |

### Done: Vocabulary Analysis
| Script | Output | Finding |
|--------|--------|---------|
| `build_vocab.py` | `vocab.txt` | Full vocabulary with frequencies |
| `filter_vocab.py` | `vocab_filtered.txt` | **~20,000 unknown terms** after applying vietnamese and english dictionary and legal dictionary (340K + 4.8M + 198K legal + abbrevs + entities) |
| `find_non_vietnamese_chars.py` | `non_vietnamese_chars.txt` | 80+ corrupted Unicode chars (smart quotes, combining diacritics, box-drawing, control chars) |

The ~20K terms are not rare legal vocabulary—they are corruptions of common Vietnamese words. Without correction, section detection and field extraction cannot work.

---

## 3. Next Steps

### Phase 1: Text Correction 
1. Run `fix_vocab.py` on `vocab_filtered.txt` → `vocab_fixes.txt` (expected ~3–5K high-confidence fixes)
2. Run `fix_vocab_nim.py` on remaining high-frequency terms → `vocab_nim_fixes.txt`
3. Build `apply_vocab_fixes.py`: apply both fix sets to all OCR files (`ocr_res/` → `ocr_fixed/`)
4. Validate: sample 100 files, measure word error rate reduction

### Phase 2: Section Parsing
1. Build `extract_sections.py`: diacritic-robust boundary detection for 5 sections using 56 header variants
2. Output: `extracted_sections/` (JSON per case)
3. Evaluate on 100 annotated cases

### Phase 3: Field Extraction
1. Build `extract_fields.py`: defendants, NOI_DUNG split, NHAN_DINH points, QUYET_DINH sub-fields
2. Build `schemas.py`: Pydantic schema with hierarchical legal citation distribution
3. Output: `extracted_fields/` (per-defendant features)
4. Field-level evaluation on annotated sample

### Phase 4: Dataset & Modeling
1. Build `structure_json.py`: orchestrator → final validated JSON
3. Train/val/test splits stratified by court, year, crime type
5. Error analysis → iterate extraction rules

---

## 4. References

1. Supreme People's Court of Vietnam. *Công báo án bản án*. https://congbobanan.toaan.gov.vn/
2. NVIDIA. *Nemotron-3.5-Parse* (OCR) & *Nemotron-3-Nano* (LLM correction).
3. Vu, T. et al. *pyvi: Vietnamese NLP Toolkit*.
---
