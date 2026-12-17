"""Pydantic output contracts for the ReasonAct agent (spec section 4.4)."""

from typing import List, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class FactBlock(BaseModel):
    defendants: List[str] = Field(default_factory=list)
    conduct: Optional[str] = None
    dates: List[str] = Field(default_factory=list)
    victims: List[str] = Field(default_factory=list)
    property_value: Optional[str] = None
    harm: Optional[str] = None
    admissions: Optional[str] = None
    prior_convictions: Optional[str] = None
    mitigation_signals: List[str] = Field(default_factory=list)
    aggravation_signals: List[str] = Field(default_factory=list)
    stated_facts: List[str] = Field(default_factory=list)
    inferred_facts: List[str] = Field(default_factory=list)
    missing_facts: List[str] = Field(default_factory=list)


class CandidateClause(BaseModel):
    Dieu: Optional[str] = None
    Khoan: Optional[str] = None
    Diem: Optional[str] = None
    offence_name: Optional[str] = None
    search_query: Optional[str] = None
    supporting_facts: Optional[str] = None
    rejection_or_downgrade_reason: Optional[str] = None


class ReasonActAnalysisOutput(BaseModel):
    facts: FactBlock = Field(default_factory=FactBlock)
    candidates: List[CandidateClause] = Field(default_factory=list)
    mitigation_factors: List[str] = Field(default_factory=list)
    aggravation_factors: List[str] = Field(default_factory=list)


class SupportingArticleAssessment(BaseModel):
    article: str
    status: str = Field(description="applicable | fact_dependent | not_applicable | not_retrieved")
    factual_trigger: Optional[str] = None
    explanation: Optional[str] = None

    _STATUS_CHOICES = ("applicable", "fact_dependent", "not_applicable", "not_retrieved")

    @field_validator("status", mode="before")
    @classmethod
    def _flatten_status(cls, v):
        # models sometimes echo the skeleton object {"schema": "...", ...}
        # instead of the plain string — recover the choice value
        if isinstance(v, dict):
            for key in ("schema", "status", "value"):
                if isinstance(v.get(key), str):
                    v = v[key]
                    break
            else:
                for val in v.values():
                    if isinstance(val, str) and val.strip() in cls._STATUS_CHOICES:
                        return val.strip()
                return "fact_dependent"
        return v


class ReasonActLegalAnalysis(BaseModel):
    selected_offence: Optional[CandidateClause] = None
    rejected_candidates: List[CandidateClause] = Field(default_factory=list)
    supporting_article_assessments: List[SupportingArticleAssessment] = Field(default_factory=list)
    sentencing_bracket: Optional[str] = None
    missing_facts: List[str] = Field(default_factory=list)
    additional_law_queries: List[str] = Field(default_factory=list)
    confidence: Optional[str] = None


class AppliedLawClause(BaseModel):
    Dieu: Optional[str] = None
    Khoan: Optional[str] = None
    Diem: Optional[str] = None
    Tinh_tiet_ap_dung: Optional[str] = None
    Bo_Luat_Va_Van_Ban_Khac: str = "BLHS"


class DefendantPrediction(BaseModel):
    Bi_Cao: str
    Phan_Tich_Phap_Ly: Optional[str] = None
    Toi_Danh: Optional[str] = None
    Applied_Law_Clauses: List[AppliedLawClause] = Field(default_factory=list)
    Phat_Tu: Optional[str] = None
    Phat_Tien: Optional[str] = None
    Trach_Nhiem_Dan_Su: Optional[str] = None


class GenerationOutput(BaseModel):
    defendants: List[DefendantPrediction] = Field(default_factory=list)
    Xu_Ly_Vat_Chung: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def _merge_defendant_fragments(cls, data):
        # truncated/multi-part answers sometimes emit defendant objects that
        # split one defendant's fields across several dicts (only the first
        # carries Bi_Cao); merge them back into the preceding defendant
        if isinstance(data, dict) and isinstance(data.get("defendants"), list):
            merged: List[dict] = []
            for d in data["defendants"]:
                if isinstance(d, dict) and merged and not d.get("Bi_Cao"):
                    for k, v in d.items():
                        if v is not None and merged[-1].get(k) in (None, "", []):
                            merged[-1][k] = v
                elif isinstance(d, dict):
                    merged.append(dict(d))
            data = {**data, "defendants": merged}
        return data


class ReasonActFinalOutput(BaseModel):
    legal_analysis: Optional[ReasonActLegalAnalysis] = None
    prediction: GenerationOutput = Field(default_factory=GenerationOutput)
