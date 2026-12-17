"""GR2 Process Package - Text processing pipeline for legal documents."""

from .extract_sections import process_file as extract_sections, main as extract_sections_main
from .extract_fields import extract_fields, generate_report, main as extract_fields_main
from .apply_vocab_fixes import load_vocab_fixes, apply_vocab_fixes_to_text, apply_fixes_to_file, main as apply_fixes_main
from .structure_json import (
    stage_apply_fixes,
    stage_extract_sections,
    stage_extract_fields,
    stage_build_final_json,
    run_full_pipeline,
    process_single_file,
    main as structure_json_main,
)
from .schemas import (
    StructuredCaseOutput,
    CaseMetadata,
    ThongTinBiCao,
    PhanQuyetToaSoTham,
    LLMExtractionOutput,
    validate_output,
    build_json_schema_prompt,
    sanitize_for_llm_schema,
)

__all__ = [
    # extract_sections
    "extract_sections",
    "extract_sections_main",
    # extract_fields
    "extract_fields",
    "generate_report",
    "extract_fields_main",
    # apply_vocab_fixes
    "load_vocab_fixes",
    "apply_vocab_fixes_to_text",
    "apply_fixes_to_file",
    "apply_fixes_main",
    # structure_json
    "stage_apply_fixes",
    "stage_extract_sections",
    "stage_extract_fields",
    "stage_build_final_json",
    "run_full_pipeline",
    "process_single_file",
    "structure_json_main",
    # schemas
    "StructuredCaseOutput",
    "CaseMetadata",
    "ThongTinBiCao",
    "PhanQuyetToaSoTham",
    "LLMExtractionOutput",
    "validate_output",
    "build_json_schema_prompt",
    "sanitize_for_llm_schema",
]