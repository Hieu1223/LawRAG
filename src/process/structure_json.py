#!/usr/bin/env python
"""
structure_json.py
─────────────────
Main pipeline orchestrator: converts raw OCR text → structured JSON for legal case prediction.

Pipeline stages:
  1. Apply vocabulary fixes (rule-based + LLM) to raw OCR text
  2. Extract sections (BI_CAO, LIEN_QUAN, NOI_DUNG_VU_AN, NHAN_DINH, QUYET_DINH)
  3. Extract sub-fields (defendants, investigation, conclusions, court assessment, verdict)
  4. (Optional) LLM-based structured extraction for final schema
  5. Validate against Pydantic schemas
  6. Output structured JSON ready for ML training

Usage:
    python src/process/structure_json.py                    # Run full pipeline
    python src/process/structure_json.py --stage sections   # Run specific stage
    python src/process/structure_json.py --file <name>.txt  # Process single file
"""

import json
import os
import sys
import argparse
import shutil
from pathlib import Path
from typing import Optional

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from process.extract_sections import process_file as extract_sections, main as extract_sections_main
from process.extract_fields import extract_fields, generate_report, main as extract_fields_main
from process.apply_vocab_fixes import apply_fixes_to_file, main as apply_fixes_main
from process.schemas import (
    StructuredCaseOutput,
    CaseMetadata,
    ThongTinBiCao,
    PhanQuyetToaSoTham,
    LLMExtractionOutput,
    validate_output,
    build_json_schema_prompt,
    sanitize_for_llm_schema,
)

BASE_DIR = Path(__file__).resolve().parents[3]
WORK_DIR = BASE_DIR / "work_dir"

# Stage directories
OCR_DIR = WORK_DIR / "ocr_res"
FIXED_DIR = WORK_DIR / "ocr_fixed"
SECTIONS_DIR = WORK_DIR / "extracted_sections"
FIELDS_DIR = WORK_DIR / "extracted_fields"
FINAL_DIR = WORK_DIR / "structured_json"

# Vocab fix files
RULE_FIX_FILE = WORK_DIR / "fix_vocab" / "vocab_fixes.txt"
NIM_FIX_FILE = WORK_DIR / "fix_vocab" / "vocab_nim_fixes.txt"


def load_vocab_fixes(rule_file: Path, nim_file: Path) -> dict[str, str]:
    """Load vocabulary fixes from both rule-based and NIM-based fix files."""
    fixes = {}
    
    for fix_file in [rule_file, nim_file]:
        if not fix_file.exists():
            continue
        with open(fix_file, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split("\t")
                if len(parts) >= 2:
                    original = parts[0]
                    fixed = parts[1]
                    # For NIM fixes, there might be multiple candidates separated by "; "
                    if "; " in fixed:
                        fixed = fixed.split("; ")[0]
                    fixes[original] = fixed
    
    return fixes


def apply_vocab_fixes_to_text(text: str, fixes: dict[str, str]) -> str:
    """Apply vocabulary fixes to text using word-boundary replacement."""
    if not fixes:
        return text
    
    # Sort by length descending to handle longer matches first
    sorted_fixes = sorted(fixes.items(), key=lambda x: -len(x[0]))
    
    result = text
    for original, fixed in sorted_fixes:
        # Use word boundaries for replacement
        pattern = r'\b' + re.escape(original) + r'\b'
        result = re.sub(pattern, fixed, result)
    
    return result


import re


def stage_apply_fixes(input_dir: Path, output_dir: Path, fixes: dict) -> int:
    """Stage 1: Apply vocabulary fixes to OCR text files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    files = sorted(input_dir.glob("*.txt"))
    print(f"Stage 1: Applying vocab fixes to {len(files)} files...")
    
    processed = 0
    for fp in files:
        try:
            text = fp.read_text(encoding="utf-8")
            fixed_text = apply_vocab_fixes_to_text(text, fixes)
            out_path = output_dir / fp.name
            out_path.write_text(fixed_text, encoding="utf-8")
            processed += 1
        except Exception as e:
            print(f"  Error processing {fp.name}: {e}")
    
    print(f"  Processed {processed}/{len(files)} files → {output_dir}")
    return processed


def stage_extract_sections(input_dir: Path, output_dir: Path) -> int:
    """Stage 2: Extract sections from fixed text."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    files = sorted(input_dir.glob("*.txt"))
    print(f"Stage 2: Extracting sections from {len(files)} files...")
    
    saved = 0
    for fp in files:
        try:
            record = extract_sections(fp)
            if not record["_missing"]:
                json_name = fp.stem + ".json"
                out_path = output_dir / json_name
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(record, f, ensure_ascii=False, indent=2)
                saved += 1
        except Exception as e:
            print(f"  Error processing {fp.name}: {e}")
    
    print(f"  Saved {saved}/{len(files)} section JSON files → {output_dir}")
    return saved


def stage_extract_fields(input_dir: Path, output_dir: Path) -> int:
    """Stage 3: Extract sub-fields from sections."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    files = sorted(input_dir.glob("*.json"))
    print(f"Stage 3: Extracting fields from {len(files)} files...")
    
    saved = 0
    for fp in files:
        try:
            with open(fp, "r", encoding="utf-8") as f:
                record = json.load(f)
            extracted = extract_fields(record)
            
            # Skip appellate cases
            if extracted["case_type"] == "phuc_tham":
                continue
            
            has_failure = (
                not extracted["DANH_SACH_BI_CAO"]
                or not extracted["NOI_DUNG_VU_AN"]["QUA_TRINH_DIEU_TRA"]
                or not extracted["NOI_DUNG_VU_AN"]["KET_LUAN_CAC_BEN"]
                or not extracted["NHAN_DINH_CUA_TOA_AN"]
                or not extracted.get("QUYET_DINH")
            )
            if not has_failure:
                out_path = output_dir / fp.name
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(extracted, f, ensure_ascii=False, indent=2)
                saved += 1
        except Exception as e:
            print(f"  Error processing {fp.name}: {e}")
    
    print(f"  Saved {saved}/{len(files)} field JSON files → {output_dir}")
    return saved


def stage_build_final_json(input_dir: Path, output_dir: Path) -> int:
    """Stage 4: Build final structured JSON with metadata and validation."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    files = sorted(input_dir.glob("*.json"))
    print(f"Stage 4: Building final structured JSON from {len(files)} files...")
    
    saved = 0
    for fp in files:
        try:
            with open(fp, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            # Build metadata from filename
            # Filename format: DD-MM-YYYY-Court-CaseNumber.txt
            stem = fp.stem
            parts = stem.split("-", 3)
            if len(parts) >= 4:
                date_str = f"{parts[2]}-{parts[1]}-{parts[0]}"  # YYYY-MM-DD
                court = parts[3].split("-")[0] if "-" in parts[3] else parts[3]
            else:
                date_str = ""
                court = ""
            
            # Determine category from directory structure or filename
            category = "hinh_su"  # default
            
            metadata = CaseMetadata(
                MA_BAN_AN=stem,
                CASE_TYPE=data.get("case_type", "unknown"),
                CATEGORY=category,
                COURT=court,
                DATE=date_str,
            )
            
            # Build THONG_TIN_CHUNG
            thong_tin_chung = {
                "Ma_Ban_An": stem,
                "Thong_Tin_Bi_Cao": data.get("DANH_SACH_BI_CAO", []),
                "Thong_Tin_Nguoi_Tham_Gia_To_Tung": data.get("NGUOI_THAM_GIA", ""),
            }
            
            # Build final structure
            final_output = StructuredCaseOutput(
                metadata=metadata,
                THONG_TIN_CHUNG=thong_tin_chung,
                NOI_DUNG_VU_AN=data.get("NOI_DUNG_VU_AN", {}),
                NHAN_DINH_CUA_TOA_AN=data.get("NHAN_DINH_CUA_TOA_AN", {}),
                QUYET_DINH=data.get("QUYET_DINH"),
            )
            
            # Validate
            validated = validate_output(final_output.model_dump(), StructuredCaseOutput)
            
            out_path = output_dir / fp.name
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(validated.model_dump(exclude_none=True), f, ensure_ascii=False, indent=2)
            saved += 1
            
        except Exception as e:
            print(f"  Error processing {fp.name}: {e}")
            import traceback
            traceback.print_exc()
    
    print(f"  Saved {saved}/{len(files)} final JSON files → {output_dir}")
    return saved


def run_full_pipeline(force: bool = False) -> dict:
    """Run the complete pipeline from OCR to structured JSON."""
    results = {}
    
    # Load vocab fixes
    print("Loading vocabulary fixes...")
    fixes = load_vocab_fixes(RULE_FIX_FILE, NIM_FIX_FILE)
    print(f"  Loaded {len(fixes)} fixes")
    
    # Stage 1: Apply fixes
    if force or not any(FIXED_DIR.glob("*.txt")):
        results["stage1_fixed"] = stage_apply_fixes(OCR_DIR, FIXED_DIR, fixes)
    else:
        print("Stage 1: Skipped (output exists, use --force to re-run)")
        results["stage1_fixed"] = len(list(FIXED_DIR.glob("*.txt")))
    
    # Stage 2: Extract sections
    if force or not any(SECTIONS_DIR.glob("*.json")):
        results["stage2_sections"] = stage_extract_sections(FIXED_DIR, SECTIONS_DIR)
    else:
        print("Stage 2: Skipped (output exists, use --force to re-run)")
        results["stage2_sections"] = len(list(SECTIONS_DIR.glob("*.json")))
    
    # Stage 3: Extract fields
    if force or not any(FIELDS_DIR.glob("*.json")):
        results["stage3_fields"] = stage_extract_fields(SECTIONS_DIR, FIELDS_DIR)
    else:
        print("Stage 3: Skipped (output exists, use --force to re-run)")
        results["stage3_fields"] = len(list(FIELDS_DIR.glob("*.json")))
    
    # Stage 4: Build final JSON
    if force or not any(FINAL_DIR.glob("*.json")):
        results["stage4_final"] = stage_build_final_json(FIELDS_DIR, FINAL_DIR)
    else:
        print("Stage 4: Skipped (output exists, use --force to re-run)")
        results["stage4_final"] = len(list(FINAL_DIR.glob("*.json")))
    
    return results


def process_single_file(filepath: Path, force: bool = False) -> dict:
    """Process a single file through the full pipeline."""
    results = {}
    
    # Load vocab fixes
    fixes = load_vocab_fixes(RULE_FIX_FILE, NIM_FIX_FILE)
    
    # Determine relative path to maintain structure
    rel_path = filepath.relative_to(OCR_DIR) if filepath.is_relative_to(OCR_DIR) else filepath.name
    
    # Stage 1: Apply fixes
    fixed_dir = FIXED_DIR / rel_path.parent
    fixed_dir.mkdir(parents=True, exist_ok=True)
    fixed_path = fixed_dir / filepath.name
    text = filepath.read_text(encoding="utf-8")
    fixed_text = apply_vocab_fixes_to_text(text, fixes)
    fixed_path.write_text(fixed_text, encoding="utf-8")
    results["fixed"] = str(fixed_path)
    
    # Stage 2: Extract sections
    sections_dir = SECTIONS_DIR / rel_path.parent
    sections_dir.mkdir(parents=True, exist_ok=True)
    record = extract_sections(fixed_path)
    if record["_missing"]:
        print(f"Warning: Missing fields in {filepath.name}: {record['_missing']}")
    sections_path = sections_dir / (filepath.stem + ".json")
    with open(sections_path, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
    results["sections"] = str(sections_path)
    
    # Stage 3: Extract fields
    fields_dir = FIELDS_DIR / rel_path.parent
    fields_dir.mkdir(parents=True, exist_ok=True)
    extracted = extract_fields(record)
    fields_path = fields_dir / (filepath.stem + ".json")
    with open(fields_path, "w", encoding="utf-8") as f:
        json.dump(extracted, f, ensure_ascii=False, indent=2)
    results["fields"] = str(fields_path)
    
    # Stage 4: Build final JSON
    final_dir = FINAL_DIR / rel_path.parent
    final_dir.mkdir(parents=True, exist_ok=True)
    
    stem = filepath.stem
    parts = stem.split("-", 3)
    if len(parts) >= 4:
        date_str = f"{parts[2]}-{parts[1]}-{parts[0]}"
        court = parts[3].split("-")[0] if "-" in parts[3] else parts[3]
    else:
        date_str = ""
        court = ""
    
    metadata = CaseMetadata(
        MA_BAN_AN=stem,
        CASE_TYPE=extracted.get("case_type", "unknown"),
        CATEGORY="hinh_su",
        COURT=court,
        DATE=date_str,
    )
    
    thong_tin_chung = {
        "Ma_Ban_An": stem,
        "Thong_Tin_Bi_Cao": extracted.get("DANH_SACH_BI_CAO", []),
        "Thong_Tin_Nguoi_Tham_Gia_To_Tung": extracted.get("NGUOI_THAM_GIA", ""),
    }
    
    final_output = StructuredCaseOutput(
        metadata=metadata,
        THONG_TIN_CHUNG=thong_tin_chung,
        NOI_DUNG_VU_AN=extracted.get("NOI_DUNG_VU_AN", {}),
        NHAN_DINH_CUA_TOA_AN=extracted.get("NHAN_DINH_CUA_TOA_AN", {}),
        QUYET_DINH=extracted.get("QUYET_DINH"),
    )
    
    validated = validate_output(final_output.model_dump(), StructuredCaseOutput)
    final_path = final_dir / (filepath.stem + ".json")
    with open(final_path, "w", encoding="utf-8") as f:
        json.dump(validated.model_dump(exclude_none=True), f, ensure_ascii=False, indent=2)
    results["final"] = str(final_path)
    
    return results


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Structure JSON pipeline: OCR text → structured legal case JSON")
    ap.add_argument("--stage", choices=["fixes", "sections", "fields", "final", "all"],
                    default="all", help="Run specific pipeline stage")
    ap.add_argument("--file", help="Process a single file (relative to ocr_res/)")
    ap.add_argument("--force", action="store_true", help="Force re-run stages even if output exists")
    ap.add_argument("--input-dir", type=Path, default=OCR_DIR, help="Input OCR directory")
    ap.add_argument("--output-dir", type=Path, default=FINAL_DIR, help="Final output directory")
    args = ap.parse_args()

    if args.file:
        filepath = args.input_dir / args.file
        if not filepath.exists():
            print(f"ERROR: File not found: {filepath}")
            return 1
        print(f"Processing single file: {filepath}")
        results = process_single_file(filepath, force=args.force)
        print(f"Results: {json.dumps(results, indent=2)}")
        return 0

    if args.stage == "all":
        results = run_full_pipeline(force=args.force)
        print("\n" + "=" * 50)
        print("PIPELINE COMPLETE")
        print("=" * 50)
        for stage, count in results.items():
            print(f"  {stage}: {count} files")
        return 0

    # Individual stages
    if args.stage == "fixes":
        fixes = load_vocab_fixes(RULE_FIX_FILE, NIM_FIX_FILE)
        count = stage_apply_fixes(args.input_dir, FIXED_DIR, fixes)
    elif args.stage == "sections":
        count = stage_extract_sections(FIXED_DIR, SECTIONS_DIR)
    elif args.stage == "fields":
        count = stage_extract_fields(SECTIONS_DIR, FIELDS_DIR)
    elif args.stage == "final":
        count = stage_build_final_json(FIELDS_DIR, args.output_dir)
    else:
        print(f"Unknown stage: {args.stage}")
        return 1

    print(f"\nStage '{args.stage}' complete: {count} files processed")
    return 0


if __name__ == "__main__":
    sys.exit(main())