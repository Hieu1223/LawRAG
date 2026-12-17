"""Prompt construction for the three ReasonAct stages (spec 4.4.2)."""

import json
from typing import List

from .llm import schema_skeleton
from .schemas import ReasonActAnalysisOutput, ReasonActLegalAnalysis, ReasonActFinalOutput

STAGE1_SYSTEM = """Bạn là bộ phận trích xuất phân tích vụ án hình sự Việt Nam trong hệ thống ReasonAct.
Bạn chỉ được trả về một JSON object hợp lệ theo đúng schema được cung cấp, không thêm giải thích, không markdown.
Quy tắc:
- KHÔNG tự sáng tạo dữ kiện. stated_facts phải có căn cứ trong văn bản; những gì suy luận phải để ở inferred_facts; những gì thiếu để ở missing_facts.
- Nếu tổng hợp vụ án chứa nhiều bị cáo (mỗi người một ngôi kể "tôi"), GIỮ RIÊNG từng bị cáo, giữ nguyên tên, KHÔNG chuyển tình tiết giảm nhẹ/tăng nặng từ người này sang người khác.
- Đề xuất 2 đến 5 ứng tội danh theo Bộ luật Hình sự (BLHS) kèm Điều/Khoản/Điểm."""


def build_stage1_payload(doc_id: str, case_fields: dict, format_notes: dict) -> str:
    payload = {
        "doc_id": doc_id,
        "case_fields": case_fields,
        "input_format": {
            "Synthetic_summary": "May be a JSON array encoded as a string.",
            "per_defendant_requirement": "Do not merge one defendant's facts into another.",
            **format_notes,
        },
        "task": [
            "Extract structured facts.",
            "List mitigating factors as atomic statements.",
            "List aggravating factors as atomic statements.",
            "Generate 2 to 5 plausible BLHS offence candidates.",
        ],
        "output_schema": schema_skeleton(ReasonActAnalysisOutput),
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


STAGE2_SYSTEM = """Bạn là bộ phận phân tích pháp luật trong hệ thống ReasonAct (Việt Nam, BLHS).
Bạn nhận: dữ kiện đã trích xuất, các ứng tội danh, văn bản điều luật đã retrieval, và các điều luật hỗ trợ bắt buộc.
Yêu cầu bắt buộc:
- CHỌN đúng một tội danh và khung hình phạt từ văn bản luật được cung cấp (selected_offence + sentencing_bracket). Các ứng còn lại đưa vào rejected_candidates kèm lý do từ chối/hạ khung.
- ĐÁNH GIÁ MỌI điều luật hỗ trợ được cung cấp trong supporting_article_assessments với status một trong: applicable | fact_dependent | not_applicable | not_retrieved.
- Chỉ được viện dẫn điều luật xuất hiện trong văn bản luật cung cấp. Nếu văn bản luật thiếu/bị cắt, liệt kê chính xác các truy vấn bổ sung (dạng "174-4-a") vào additional_law_queries; nếu không thì để mảng rỗng.
- Liệt kê missing_facts có thể làm thay đổi kết quả.
- Trả về duy nhất một JSON object hợp lệ theo schema, không markdown."""


def build_stage2_payload(analysis: dict, offense_articles: List[dict],
                         supporting_articles: List[dict]) -> str:
    payload = {
        "extracted_facts": analysis.get("facts", {}),
        "candidate_offences": analysis.get("candidates", []),
        "mitigation_factors": analysis.get("mitigation_factors", []),
        "aggravation_factors": analysis.get("aggravation_factors", []),
        "retrieved_offence_articles": offense_articles,
        "retrieved_supporting_articles": supporting_articles,
        "output_schema": schema_skeleton(ReasonActLegalAnalysis),
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


FINAL_SYSTEM = """Bạn là bộ phận tổng hợp phán quyết trong hệ thống ReasonAct (BLHS Việt Nam).
Nguyên tắc tối thượng: VĂN BẢN LUẬT quyết định kết quả. Án lệ retrieved chỉ được dùng để loại suy và hiệu chỉnh mức án — KHÔNG được dùng để chọn điều luật thay văn bản luật.
Bạn nhận: payload vụ án, phân tích pháp luật đã validate, điều luật tội danh + điều luật hỗ trợ, tóm tắt vụ án tương tự, và các ví dụ hiệu chỉnh lượng hình (án đề nghị của VKS, tình tiết tòa thừa nhận, mức tù thực tế).
Yêu cầu:
- Dự đoán theo TỪNG bị cáo: tội danh, các điều khoản áp dụng (Dieu/Khoan/Diem + tình tiết áp dụng + BLHS), phạt tù, phạt tiền, trách nhiệm dân sự; và xử lý vật chứng chung.
- Mức án phải nằm trong khung hình phạt của điều luật đã chọn và được hiệu chỉnh bởi án lệ tương tự (nêu căn cứ so sánh trong Phan_Tich_Phap_Ly).
- Trả về duy nhất một JSON object hợp lệ theo schema, không markdown."""


def build_final_payload(case_payload: dict, legal_analysis: dict,
                        offense_articles: List[dict], supporting_articles: List[dict],
                        similar_cases: List[dict], calibration: List[dict]) -> str:
    payload = {
        "case_payload": case_payload,
        "validated_legal_analysis": legal_analysis,
        "retrieved_offence_articles": offense_articles,
        "retrieved_supporting_articles": supporting_articles,
        "similar_case_summaries": similar_cases,
        "sentencing_calibration_cases": calibration,
        "note": "Statutory law controls the result; retrieved cases are for analogy and sentence calibration only.",
        "output_schema": schema_skeleton(ReasonActFinalOutput),
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)
