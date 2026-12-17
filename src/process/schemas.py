"""Shared Pydantic schemas for structured legal case data.

This module defines the canonical JSON schema for Vietnamese court verdicts
extracted from the Supreme People's Court database.
"""

from __future__ import annotations

from typing import Any, List, Optional
from pydantic import BaseModel, Field


class CanCuDieuLuat(BaseModel):
    """Legal citation entry."""
    Diem: Optional[str] = Field(
        None, description="Legal point (điểm). Provide lowercase letter like 'a' or null if not present."
    )
    Khoan: Optional[str] = Field(
        None, description="Legal clause (khoản) number. Use numeric string like '1' or null if not present."
    )
    Dieu: Optional[str] = Field(
        None, description="Legal article (Điều) number. Use numeric string like '173' or null if not present."
    )
    Bo_Luat_Va_Van_Ban_Khac: Optional[str] = Field(
        None, description="Law or other legal document identifier (e.g., BLHS, BLTTHS). Keep the short code or full name if known."
    )


class ThongTinBiCao(BaseModel):
    """Defendant/accused personal information."""
    Ho_Ten: str = Field(..., description="Defendant full name exactly as it appears in the case text.")
    Ngay_Sinh: Optional[str] = Field(
        None, description="Date of birth when available. Prefer ISO-ish formats 'YYYY-MM-DD' or a concise representation from text."
    )
    Noi_Cu_Tru: Optional[str] = Field(
        None, description="Place of residence string extracted from the text; keep as concise address or locality."
    )
    Nghe_Nghiep: Optional[str] = Field(None, description="Occupation if mentioned; otherwise null.")
    Trinh_Do_Van_Hoa: Optional[str] = Field(None, description="Education level if mentioned; otherwise null.")
    Dan_Toc: Optional[str] = Field(None, description="Ethnicity when present; otherwise null.")
    Gioi_Tinh: Optional[str] = Field(None, description="Gender if determinable (Nam/Nữ) or null.")
    Ton_Giao: Optional[str] = Field(None, description="Religion if mentioned; otherwise null.")
    Quoc_Tich: Optional[str] = Field(None, description="Nationality if mentioned; otherwise null.")
    Hoan_Canh_Gia_Dinh: Optional[str] = Field(None, description="Concise family circumstance summary if present; otherwise null.")
    Tien_An: Optional[str] = Field(None, description="Previous convictions summary if present; otherwise null.")
    Tien_Su: Optional[str] = Field(None, description="Prior criminal history details if present; otherwise null.")
    Chi_Tiet_Nhan_Than: Optional[str] = Field(None, description="Details about relatives or next-of-kin if present; otherwise null.")
    Ngay_Tam_Giam: Optional[str] = Field(None, description="Date of temporary detention if present; otherwise null.")
    Trang_Thai_Co_Mat: Optional[str] = Field(None, description="Presence status at trial (Có mặt/Tạm vắng) if present; otherwise null.")


class PhanQuyetToaSoTham(BaseModel):
    """First-instance court decision per defendant."""
    Bi_Cao: str = Field(description="Defendant name the court decision applies to; must match a ThongTinBiCao entry.")
    Can_Cu_Dieu_Luat: List[CanCuDieuLuat] = Field(
        default_factory=list, description="List of legal citations used in the court's decision."
    )
    Pham_Toi: List[str] = Field(
        default_factory=list, description="List of offense names mentioned in the decision; may contain multiple distinct offense strings."
    )
    Phat_Tu: Optional[str] = Field(
        None, description="Imprisonment sentence text imposed by the court; keep concrete final total imprisonment length if present."
    )
    Phat_Tien: Optional[str] = Field(None, description="Monetary fine text imposed by the court; otherwise null.")
    An_Phi: Optional[str] = Field(None, description="Court fee decision text if present; otherwise null.")
    Hinh_Phat_Bo_Sung: Optional[str] = Field(None, description="Any supplementary punishments applied by the court; otherwise null.")
    Hinh_Phat_Bo_Sung_index: Optional[int] = Field(
        None, description="Index of the supplementary punishments in the NHAN_DINH_CUA_TOA_AN section; If there is no supplementary punishments, return null."
    )
    Trach_Nhiem_Dan_Su: Optional[str] = Field(None, description="Civil liability decision text if present; otherwise null.")
    Tang_nang: Optional[str] = Field(None, description="Aggravating circumstances text if present; otherwise null.")
    Tang_nang_index: Optional[int] = Field(
        None, description="Index of the aggravating circumstances in the NHAN_DINH_CUA_TOA_AN section; If there is no aggravating circumstances, return null."
    )
    Giam_nhe: Optional[str] = Field(None, description="Mitigating circumstances text if present; otherwise null.")
    Giam_nhe_index: Optional[int] = Field(
        None, description="Index of the mitigating circumstances in the NHAN_DINH_CUA_TOA_AN section; If there is no mitigating circumstances, return null."
    )


class DeNghiVKS(BaseModel):
    """Prosecutor's recommendation per defendant."""
    Bi_Cao: str = Field(description="Defendant name the prosecutor's recommendation applies to; must match a ThongTinBiCao entry.")
    Pham_Toi: List[str] = Field(
        default_factory=list, description="List of offense names mentioned in the recommendation; may contain multiple distinct offense strings."
    )
    Phat_Tu: Optional[str] = Field(
        None, description="Recommended imprisonment sentence text; keep concrete length if present."
    )


class LLMExtractionOutput(BaseModel):
    """Complete LLM extraction output for a single case (sơ thẩm)."""
    THONG_TIN_BI_CAO: List[ThongTinBiCao]
    DE_NGHI_CUA_VIEN_KIEM_SAT: List[DeNghiVKS]
    PHAN_QUYET_CUA_TOA_SO_THAM: List[PhanQuyetToaSoTham]
    XU_LY_VAT_CHUNG: Optional[str] = Field(
        None, description="How physical evidence was handled according to the case-level decision; one value per case, not per defendant."
    )


class VerdictOnlyOutput(BaseModel):
    """Minimal output for verdict-only extraction."""
    PHAN_QUYET_CUA_TOA_SO_THAM: List[PhanQuyetToaSoTham]


class CaseMetadata(BaseModel):
    """Case-level metadata."""
    MA_BAN_AN: str = Field(description="Case ID from filename (e.g., 01-02-2023-Soc_Trang-2ta1166871t1cvn)")
    CASE_TYPE: str = Field(description="Case type: 'so_tham' (first instance) or 'phuc_tham' (appeal)")
    CATEGORY: str = Field(description="Legal category: hinh_su, dan_su, hon_nhan, kinh_te, hanh_chinh, lao_dong")
    COURT: Optional[str] = Field(None, description="Court name")
    DATE: Optional[str] = Field(None, description="Trial date in ISO format if available")


class StructuredCaseOutput(BaseModel):
    """Final structured JSON output for a legal case."""
    metadata: CaseMetadata
    THONG_TIN_CHUNG: dict = Field(description="General case info including defendant list and participants")
    NOI_DUNG_VU_AN: dict = Field(description="Case content: investigation process and parties' conclusions")
    NHAN_DINH_CUA_TOA_AN: dict = Field(description="Court's assessment split by numbered points")
    QUYET_DINH: Optional[str] = Field(None, description="Cleaned verdict text")
    DE_NGHI_CUA_VIEN_KIEM_SAT: Optional[str] = Field(None, description="Prosecutor's recommendations text")
    PHAN_QUYET_CUA_TOA_SO_THAM: Optional[str] = Field(None, description="First-instance court decisions text (for appeals)")
    usage: Optional[dict] = Field(None, description="API usage metadata (tokens, cost, provider)")
    warnings: Optional[list] = Field(None, description="Extraction warnings if any")


# ──────────────────────────────────────────────────────────────────────────────
# SCHEMA BUILDER FOR PROMPTS
# ──────────────────────────────────────────────────────────────────────────────

def build_json_schema_prompt(schema: type[BaseModel]) -> str:
    """Render a prompt-friendly JSON skeleton that includes per-field instructions.

    Returns a pretty JSON string ready to be inserted into system prompts.
    """
    # Use Pydantic's json_schema to generate the skeleton
    json_schema = schema.model_json_schema()
    
    def simplify_schema(node: dict[str, Any], defs: dict[str, Any]) -> Any:
        """Recursively simplify schema for prompt display."""
        if not isinstance(node, dict):
            return node
        
        # Handle $ref
        if "$ref" in node:
            ref_name = node["$ref"].split("/")[-1]
            return simplify_schema(defs.get(ref_name, node), defs)
        
        # Handle type
        if "type" in node:
            t = node["type"]
            desc = node.get("description", "")
            if t == "object":
                props = node.get("properties", {})
                result = {}
                for k, v in props.items():
                    result[k] = simplify_schema(v, defs)
                if desc:
                    result["_description"] = desc
                return result
            elif t == "array":
                items = node.get("items", {})
                return [simplify_schema(items, defs)]
            elif t == "string":
                if desc:
                    return f"string // {desc}"
                return "string"
            elif t == "integer":
                if desc:
                    return f"integer // {desc}"
                return "integer"
            elif t == "number":
                if desc:
                    return f"number // {desc}"
                return "number"
            elif t == "boolean":
                if desc:
                    return f"boolean // {desc}"
                return "boolean"
            elif t == "null":
                return "null"
        
        # Handle anyOf/oneOf (for Optional)
        if "anyOf" in node or "oneOf" in node:
            branches = node.get("anyOf") or node.get("oneOf")
            non_null = [b for b in branches if b.get("type") != "null"]
            if len(non_null) == 1:
                result = simplify_schema(non_null[0], defs)
                if isinstance(result, str):
                    return f"{result} | null"
                return result
            return [simplify_schema(b, defs) for b in non_null]
        
        return node
    
    defs = json_schema.get("$defs", {})
    simplified = simplify_schema(json_schema, defs)
    
    import json
    return json.dumps(simplified, ensure_ascii=False, indent=2)


# ──────────────────────────────────────────────────────────────────────────────
# SCHEMA VALIDATION HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def validate_output(data: dict, schema_class: type[BaseModel]) -> BaseModel:
    """Validate and parse output data against schema."""
    return schema_class.model_validate(data)


def sanitize_for_llm_schema(schema_class: type[BaseModel]) -> dict:
    """Convert Pydantic schema to LLM-compatible format (strip unsupported fields)."""
    UNSUPPORTED = {"default", "title", "$schema", "$id", "examples", "contentEncoding", "format"}
    
    raw = schema_class.model_json_schema()
    
    def clean(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {
                k: clean(v)
                for k, v in obj.items()
                if k not in UNSUPPORTED and k != "$defs"
            }
        if isinstance(obj, list):
            return [clean(i) for i in obj]
        return obj
    
    return clean(raw)