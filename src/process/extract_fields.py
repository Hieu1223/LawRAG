#!/usr/bin/env python
"""
extract_fields.py
─────────────────
Rule-based field extraction from Vietnamese caselaw JSON files (output of extract_sections.py).

Extracts:
  - DANH_SACH_BI_CAO           (defendant list — raw text per defendant)
  - NOI_DUNG_VU_AN
      ├── QUA_TRINH_DIEU_TRA   (investigation process)
      └── KET_LUAN_CAC_BEN     (conclusions of related parties / indictment)
  - NHAN_DINH_CUA_TOA_AN       (court's assessment split by numbered points)
  - QUYET_DINH                 (verdict text, cleaned)

Usage:
    python src/process/extract_fields.py
    python src/process/extract_fields.py --input-dir ./work_dir/extracted_sections --output-dir ./work_dir/extracted_fields
    python src/process/extract_fields.py --file <name>.json

Requires: Python 3.10+
"""

import json
import re
import sys
import argparse
import unicodedata
from pathlib import Path
from typing import Optional

BASE_DIR = Path(__file__).resolve().parents[3]
WORK_DIR = BASE_DIR / "work_dir"
INPUT_DIR = WORK_DIR / "extracted_sections"
OUTPUT_DIR = WORK_DIR / "extracted_fields"

# ──────────────────────────────────────────────────────────────────────────────
# TEXT HELPERS (reused from extract_sections.py)
# ──────────────────────────────────────────────────────────────────────────────

def strip_diacritics(text: str) -> str:
    """Remove Vietnamese diacritics/tone marks, keep base latin chars."""
    nfkd = unicodedata.normalize("NFD", text)
    result = "".join(c for c in nfkd if unicodedata.category(c) != "Mn")
    return result.replace("Đ", "D").replace("đ", "d")


def norm(text: str) -> str:
    """Normalize for matching: strip markdown + diacritics + uppercase."""
    s = re.sub(r"^#{1,6}\s*", "", text.strip())
    s = s.replace("*", "").replace("\\", "").strip()
    return strip_diacritics(s).upper()


def norm_lower(text: str) -> str:
    """Normalize but keep lowercase (for case-insensitive regex on original)."""
    return strip_diacritics(text).lower()


# ──────────────────────────────────────────────────────────────────────────────
# CASE TYPE DETECTION
# ──────────────────────────────────────────────────────────────────────────────

def detect_case_type(bi_cao: Optional[str], noi_dung: Optional[str] = None) -> str:
    """Detect whether this is a 'phuc_tham' (appeal) or 'so_tham' (first instance)."""
    if not bi_cao:
        if noi_dung:
            n_nd = norm(noi_dung[:3000])
            if "BAN AN" in n_nd and "SO THAM" in n_nd:
                return "phuc_tham"
        return "unknown"
    n = norm(bi_cao)
    if "PHUC THAM" in n:
        return "phuc_tham"
    if "SO THAM" in n:
        return "so_tham"
    if "KHANG CAO" in n or "KHANG NGHI" in n:
        return "phuc_tham"
    return "unknown"


# ──────────────────────────────────────────────────────────────────────────────
# DEFENDANT LIST EXTRACTION
# ──────────────────────────────────────────────────────────────────────────────

def extract_danh_sach_bi_cao(bi_cao: Optional[str]) -> Optional[list[str]]:
    """Extract defendant list from BI_CAO section as a list of individual defendants.

    Strips the opening trial-date preamble (everything before first defendant).
    Defendants are identified by: numbered list (1., 2.) or bold name (**Name**)
    or 'sinh ngày/sinh năm' pattern.
    Returns a list where each element is one defendant's full info text.
    """
    if not bi_cao:
        return None

    lines = bi_cao.split("\n")
    start_idx = 0

    # Find where defendants start
    for i, line in enumerate(lines):
        stripped = line.strip()
        n = norm(stripped)
        # Numbered defendant: "1. Name" or "- 1. Name"
        if re.match(r"^[-\s]*\d+\.\s+", stripped):
            context = "\n".join(lines[i:min(i+3, len(lines))])
            if re.search(r"sinh\s+(?:ngày|năm)", context, re.IGNORECASE):
                start_idx = i
                break
        # Bold name: **Name**
        if re.match(r"^[-\s]*\*\*[^*]+\*\*", stripped):
            context = "\n".join(lines[i:min(i+3, len(lines))])
            if re.search(r"sinh\s+(?:ngày|năm)", context, re.IGNORECASE):
                start_idx = i
                break
        # Direct defendant mention pattern (single defendant, no numbering)
        if re.search(r"(?:đối với|bị cáo)[:\s]", stripped, re.IGNORECASE):
            if re.search(r"sinh\s+(?:ngày|năm)", stripped, re.IGNORECASE):
                start_idx = i
                break
        # "Các bị cáo kháng cáo:" pattern
        if "BI CAO" in n and ("KHANG CAO" in n or "SINH" in n):
            start_idx = i
            break

    full_text = "\n".join(lines[start_idx:]).strip()
    if not full_text:
        return None

    # ── Split into individual defendants by numbered pattern ──
    defendant_pattern = r'^[-\s]*(?:\*\*)?\d+\s*[.\)]\s*'

    starts = []
    for m in re.finditer(defendant_pattern, full_text, re.MULTILINE):
        end_check = min(m.start() + 500, len(full_text))
        context = full_text[m.start():end_check]
        if re.search(r"sinh\s+(?:ngày|năm)", context, re.IGNORECASE):
            starts.append(m.start())

    if len(starts) >= 2:
        defendants = []
        for idx, pos in enumerate(starts):
            end = starts[idx + 1] if idx + 1 < len(starts) else len(full_text)
            chunk = full_text[pos:end].strip()
            chunk = re.sub(
                r'\n\s*\(\s*[Cc]ác\s+bị\s+cáo\s+.*?\)\s*$', '', chunk
            ).strip()
            if chunk:
                defendants.append(chunk)
        return defendants if defendants else None
    elif len(starts) == 1:
        chunk = full_text[starts[0]:].strip()
        chunk = re.sub(
            r'\n\s*\(\s*[Cc]ác\s+bị\s+cáo\s+.*?\)\s*$', '', chunk
        ).strip()
        return [chunk] if chunk else None
    else:
        full_text = re.sub(
            r'\n\s*\(\s*[Cc]ác\s+bị\s+cáo\s+.*?\)\s*$', '', full_text
        ).strip()
        return [full_text] if full_text else None


# ──────────────────────────────────────────────────────────────────────────────
# NOI_DUNG_VU_AN SUB-FIELD EXTRACTION
# ──────────────────────────────────────────────────────────────────────────────

def _find_cao_trang_pos(text: str) -> int:
    """Find position of the indictment marker ('bản cáo trạng số' or similar)."""
    patterns = [
        r'(?:tại\s+)?(?:bản\s+)?cáo\s+trạng(?:\s+số)?\s*[:\.]?\s*\d',
        r'(?:tại\s+)?(?:bản\s+)?cáo\s+trạng(?:\s+của)?\s+viện\s+kiểm\s+sát',
        r'đại\s+di[ệễ]n\s+viện\s+kiểm\s+sát.*?(?:phát\s+biểu|thực\s+hành|có\s+ý\s+kiến|giữ\s+nguyên|rút|tham\s+gia)',
        r'tại\s+phiên\s+tò?a(?:.*?đại\s+di[ệễ]n)?\s+viện\s+kiểm\s+sát',
    ]
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE | re.DOTALL)
        if m:
            return m.start()

    t_norm = norm_lower(text)
    alt_patterns = [
        r'(?:tai\s+)?(?:ban\s+)?cao\s+trang(?:\s+so)?\s*[:\. ]*\d',
        r'(?:tai\s+)?(?:ban\s+)?cao\s+trang(?:\s+cua)?\s+vien\s+kiem\s+sat',
        r'dai\s+dien\s+vien\s+kiem\s+sat.*?(?:phat\s+bieu|thuc\s+hanh|co\s+y\s+kien|giu\s+nguyen|rut|tham\s+gia)',
        r'tai\s+phien\s+toa(?:.*?dai\s+dien)?\s+vien\s+kiem\s+sat',
    ]
    for pat in alt_patterns:
        m = re.search(pat, t_norm, re.DOTALL)
        if m:
            return m.start()

    return -1


def extract_noi_dung_sub_fields(noi_dung: Optional[str], case_type: str) -> dict:
    result = {
        "QUA_TRINH_DIEU_TRA": None,
        "KET_LUAN_CAC_BEN": None,
    }
    if not noi_dung:
        return result

    text = noi_dung
    header_match = re.match(
        r'^(?:#{1,6}\s*)?(?:\*{1,2})?N[ỘÔO]I\s+DUNG\s+V[ỤU]\s+[AÁ]N\s*:?\s*(?:\*{1,2})?\s*\n?',
        text, re.IGNORECASE
    )
    if header_match:
        text = text[header_match.end():]

    cao_trang_pos = _find_cao_trang_pos(text)

    if cao_trang_pos >= 0:
        result["QUA_TRINH_DIEU_TRA"] = text[:cao_trang_pos].strip() or None
        result["KET_LUAN_CAC_BEN"] = text[cao_trang_pos:].strip() or None
    else:
        result["QUA_TRINH_DIEU_TRA"] = text.strip() or None

    return result


# ──────────────────────────────────────────────────────────────────────────────
# NHAN_DINH SECTION EXTRACTION
# ──────────────────────────────────────────────────────────────────────────────

def extract_nhan_dinh_points(nhan_dinh: Optional[str]) -> Optional[dict[str, str]]:
    """Split NHAN_DINH into numbered points keyed by "[number]".

    A point starts at line-begin markers like:
      - [1] ...
      [2] ...
      * [3] ...
            #### [4] ...
            **[5]** ...
    """
    if not nhan_dinh:
        return None

    text = nhan_dinh.strip()
    if not text:
        return None

    point_re = re.compile(
        r'(?m)^\s*(?:#{1,6}\s*)?(?:[-*+]\s*)?(?:\*\*)?\[\s*(\d+)\s*\](?:\*\*)?\s*(?:[.)\-:]\s*)?'
    )
    matches = list(point_re.finditer(text))

    if not matches:
        return {"[1]": text}

    result: dict[str, str] = {}
    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        key = f"[{m.group(1)}]"
        value = text[start:end].strip()

        if not value:
            continue
        if key in result:
            result[key] = f"{result[key]}\n\n{value}".strip()
        else:
            result[key] = value

    return result or None


# ──────────────────────────────────────────────────────────────────────────────
# VERDICT SUB-FIELD EXTRACTION (shared for sơ thẩm & phúc thẩm)
# ──────────────────────────────────────────────────────────────────────────────

def extract_verdict_sub_fields(text: str) -> dict:
    """Extract sub-fields from a verdict text block (QUYET_DINH or sơ thẩm verdict).

    Returns: {CAN_CU_DIEU_LUAT, PHAM_TOI, PHAT_TU, PHAT_TIEN, AN_PHI}
    """
    result = {
        "CAN_CU_DIEU_LUAT": None,
        "PHAM_TOI": None,
        "PHAT_TU": None,
        "PHAT_TIEN": None,
        "AN_PHI": None,
    }

    if not text:
        return result

    # ── Căn cứ điều luật ─────────────────────────────────────────────
    legal_basis_patterns = [
        r'([Cc]ăn\s+cứ[:*\s]*(?:vào\s+)?.*?(?:[Đđ]iều\s+\d+.*?)(?:Bộ\s+luật|BLHS|BLTTHS)[\w\s]*)',
        r'([Áá]p\s+dụng[:*\s]*.*?(?:[Đđ]iều\s+\d+.*?)(?:Bộ\s+luật|BLHS|BLTTHS)[\w\s]*)',
    ]
    all_bases = []
    for pat in legal_basis_patterns:
        for m in re.finditer(pat, text, re.DOTALL):
            candidate = m.group(1).strip()
            if len(candidate) < 1000:
                all_bases.append(candidate)
    if all_bases:
        result["CAN_CU_DIEU_LUAT"] = "\n".join(all_bases)

    # ── Phạm tội ─────────────────────────────────────────────────────
    crime_patterns = [
        r'(?:phạm\s+tội|về\s+tội)\s*:?\s*["“”\u201c\u201d]([^"“”\u201c\u201d]+)["“”\u201c\u201d]',
        r'(?:tội)\s*["“”\u201c\u201d]([^"“”\u201c\u201d]+)["“”\u201c\u201d]',
        r'phạm\s+tội\s*:\s*([A-ZÀ-Ỹ][^.;\n]{3,80})',
        r'phạm\s+tội\s+([A-ZÀ-Ỹ][a-zà-ỹ\s]{2,}(?:[a-zà-ỹ]+\s*){1,12}[a-zà-ỹ]+)',
    ]
    crimes = set()
    for pat in crime_patterns:
        for m in re.finditer(pat, text, re.IGNORECASE):
            crime_name = m.group(1).strip().rstrip(',. ')
            if crime_name and len(crime_name) > 2:
                crimes.add(crime_name)
    if crimes:
        result["PHAM_TOI"] = "; ".join(sorted(crimes))

    # ── Phạt tù ──────────────────────────────────────────────────────
    sentence_patterns = [
        r'[Xx]ử\s+phạt[:\s]+.*?(\d+\s*\([^)]+\)\s*(?:năm|tháng)\s*(?:\d+\s*\([^)]+\)\s*(?:năm|tháng))?\s*tù(?:\s+(?:giam|nhưng\s+cho\s+hưởng\s+án\s+treo))?)',
        r'[Xx]ử\s+phạt.*?(\d+[\s\(]*[^)]*[\)]*\s*(?:năm|tháng)(?:\s+\d+[\s\(]*[^)]*[\)]*\s*(?:năm|tháng))?\s*tù)',
        r'[Xx]ử\s+phạt.*?(\d+[\s\(]*[^)]*[\)]*\s*(?:năm|tháng)(?:\s+\d+[\s\(]*[^)]*[\)]*\s*(?:năm|tháng))?\s*cải\s+tạo\s+không\s+giam\s+giữ)',
        r'[Xx]ử\s+phạt.*?(tù\s+chung\s+thân)',
        r'[Xx]ử\s+phạt.*?(tử\s+hình)',
    ]
    sentences = []
    for pat in sentence_patterns:
        for m in re.finditer(pat, text, re.IGNORECASE | re.DOTALL):
            sent = m.group(1).strip()
            if sent and sent not in sentences:
                sentences.append(sent)
        if sentences:
            break
    if sentences:
        result["PHAT_TU"] = "; ".join(sentences)

    # ── Phạt tiền ────────────────────────────────────────────────────
    fine_patterns = [
        r'(?:[Pp]hạt\s+(?:bổ\s+sung\s+)?(?:tiền|mỗi\s+bị\s+cáo)|[Pp]hạt\s+tiền).*?(\d[\d.,]+)\s*(?:đồng|VND)',
        r'(?:phạt\s+bổ\s+sung).*?số\s+tiền\s+(\d[\d.,]+)\s*(?:đồng|VND)',
    ]
    fines = []
    for pat in fine_patterns:
        for m in re.finditer(pat, text, re.IGNORECASE):
            fines.append(m.group(0).strip())
    if fines:
        result["PHAT_TIEN"] = "; ".join(fines)

    # ── Án phí ───────────────────────────────────────────────────────
    an_phi_patterns = [
        r'(?:[Áá]n\s+phí[^.\n]{0,200}?(?:\d[\d.,]+\s*(?:đồng|VND|đ)[^.\n]*))',
        r'(?:\d[\d.,]+\s*(?:\([^)]*\)\s*)?(?:đồng|đ)\s*[^.\n]{0,150}?án\s+phí[^.\n]*)',
        r'(?:phải\s+(?:chịu|nộp)\s+\d[\d.,]+\s*(?:\([^)]*\)\s*)?(?:đồng|đ)[^.\n]{0,150}?án\s+phí[^.\n]*)',
        r'(?:[Áá]n\s+phí[^.\n]{0,200}?(?:không\s+phải\s+(?:nộp|chịu)|được\s+miễn)[^.\n]*)',
        r'(?:không\s+phải\s+(?:chịu|nộp)\s+[^.\n]{0,150}?án\s+phí[^.\n]*)',
        r'(?:không\s+phải\s+án\s+phí[^.\n]*)',
        r'(?:miễn[^.\n]{0,150}?án\s+phí[^.\n]*)',
    ]
    an_phi_matches = []
    captured_spans = []
    for pat in an_phi_patterns:
        for m in re.finditer(pat, text, re.IGNORECASE):
            ms, me = m.start(), m.end()
            if any(not (me <= cs or ms >= ce) for cs, ce in captured_spans):
                continue
            captured_spans.append((ms, me))
            an_phi_matches.append(m.group(0).strip())
    if an_phi_matches:
        result["AN_PHI"] = "; ".join(an_phi_matches)

    return result


# ──────────────────────────────────────────────────────────────────────────────
# QUYET_DINH SECTION CLEANUP
# ──────────────────────────────────────────────────────────────────────────────

def clean_quyet_dinh(quyet_dinh: Optional[str]) -> Optional[str]:
    """Strip trailing 'Nơi nhận' / signatory block from QUYET_DINH."""
    if not quyet_dinh:
        return None

    cut_patterns = [
        r'\n\s*(?:#{1,6}\s*)?(?:\*{0,2})?(?:Nơi\s+nhận|NOI\s+NHAN)\s*[:\.]',
        r'\n\s*(?:#{1,6}\s*)?TM\.\s+H[ỘO]I\s+[ĐD][ỒO]NG',
    ]

    text = quyet_dinh
    earliest_cut = len(text)
    for pat in cut_patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m and m.start() < earliest_cut:
            earliest_cut = m.start()

    if earliest_cut < len(text):
        text = text[:earliest_cut].strip()

    return text if text else None


# ──────────────────────────────────────────────────────────────────────────────
# MAIN EXTRACTION PIPELINE
# ──────────────────────────────────────────────────────────────────────────────

def extract_fields(record: dict) -> dict:
    """Extract all target fields from one caselaw JSON record."""

    bi_cao = record.get("BI_CAO")
    lien_quan = record.get("LIEN_QUAN")
    noi_dung = record.get("NOI_DUNG_VU_AN")
    nhan_dinh = record.get("NHAN_DINH")
    quyet_dinh = record.get("QUYET_DINH")

    # 1. Case type
    case_type = detect_case_type(bi_cao, noi_dung)

    # 2. Defendant list
    danh_sach_bi_cao = extract_danh_sach_bi_cao(bi_cao)

    # 3. NOI_DUNG sub-fields
    noi_dung_fields = extract_noi_dung_sub_fields(noi_dung, case_type)

    # 4. Court's assessment split by numbered points
    nhan_dinh_text = extract_nhan_dinh_points(nhan_dinh)

    # 5. Clean QUYET_DINH
    quyet_dinh_clean = clean_quyet_dinh(quyet_dinh)

    return {
        "filename": record.get("filename"),
        "case_type": case_type,
        "DANH_SACH_BI_CAO": danh_sach_bi_cao,
        "NGUOI_THAM_GIA": lien_quan,
        "NOI_DUNG_VU_AN": {
            "QUA_TRINH_DIEU_TRA": noi_dung_fields["QUA_TRINH_DIEU_TRA"],
            "KET_LUAN_CAC_BEN": noi_dung_fields["KET_LUAN_CAC_BEN"],
        },
        "NHAN_DINH_CUA_TOA_AN": nhan_dinh_text,
        "QUYET_DINH": quyet_dinh_clean,
    }


# ──────────────────────────────────────────────────────────────────────────────
# REPORT GENERATION
# ──────────────────────────────────────────────────────────────────────────────

def _preview(text, max_len: int = 120) -> str:
    """Return a short preview of text for reporting."""
    if text is None:
        return "NULL"
    if isinstance(text, dict):
        s = json.dumps(text, ensure_ascii=False)
    else:
        s = str(text)
    s = s.replace("\n", " ").strip()
    if len(s) > max_len:
        return s[:max_len] + "..."
    return s


def generate_report(results: list[dict]) -> str:
    """Generate summary report over all extraction results."""
    total = len(results)
    if total == 0:
        return "No files processed."

    type_counts = {}
    for r in results:
        ct = r["case_type"]
        type_counts[ct] = type_counts.get(ct, 0) + 1

    field_stats = {
        "DANH_SACH_BI_CAO": 0,
        "NOI_DUNG.QUA_TRINH_DIEU_TRA": 0,
        "NOI_DUNG.KET_LUAN_CAC_BEN": 0,
        "NHAN_DINH_CUA_TOA_AN": 0,
        "QUYET_DINH": 0,
    }

    failed_files = {k: [] for k in field_stats}

    for r in results:
        fname = r["filename"]

        if r["DANH_SACH_BI_CAO"]:
            field_stats["DANH_SACH_BI_CAO"] += 1
        else:
            failed_files["DANH_SACH_BI_CAO"].append(fname)

        if r["NOI_DUNG_VU_AN"]["QUA_TRINH_DIEU_TRA"]:
            field_stats["NOI_DUNG.QUA_TRINH_DIEU_TRA"] += 1
        else:
            failed_files["NOI_DUNG.QUA_TRINH_DIEU_TRA"].append(fname)

        if r["NOI_DUNG_VU_AN"]["KET_LUAN_CAC_BEN"]:
            field_stats["NOI_DUNG.KET_LUAN_CAC_BEN"] += 1
        else:
            failed_files["NOI_DUNG.KET_LUAN_CAC_BEN"].append(fname)

        if r["NHAN_DINH_CUA_TOA_AN"]:
            field_stats["NHAN_DINH_CUA_TOA_AN"] += 1
        else:
            failed_files["NHAN_DINH_CUA_TOA_AN"].append(fname)

        if r.get("QUYET_DINH"):
            field_stats["QUYET_DINH"] += 1
        else:
            failed_files["QUYET_DINH"].append(fname)

    lines = []
    lines.append("=" * 80)
    lines.append("CASELAW FIELD EXTRACTION — TEST REPORT")
    lines.append("=" * 80)
    lines.append(f"\nTotal files processed: {total}")
    lines.append(f"\nCase type distribution:")
    for ct, cnt in sorted(type_counts.items()):
        lines.append(f"  {ct:15s} : {cnt:3d} ({100*cnt/total:.1f}%)")

    lines.append(f"\n{'─' * 80}")
    lines.append("FIELD EXTRACTION SUCCESS RATES")
    lines.append(f"{'─' * 80}")
    lines.append(f"{'Field':<45s} {'Success':>8s} {'Total':>8s} {'Rate':>8s}")
    lines.append(f"{'─' * 45} {'─' * 8} {'─' * 8} {'─' * 8}")

    for field, count in field_stats.items():
        denom = total
        label = field
        rate = f"{100*count/denom:.1f}%" if denom > 0 else "N/A"
        lines.append(f"{label:<45s} {count:>8d} {denom:>8d} {rate:>8s}")

    lines.append(f"\n{'─' * 80}")
    lines.append("FAILED FILES PER FIELD (showing max 10)")
    lines.append(f"{'─' * 80}")

    for field, fnames in failed_files.items():
        if not fnames:
            continue
        lines.append(f"\n  {field} ({len(fnames)} failures):")
        for fn in fnames:
            lines.append(f"    ✗ {fn}")

    return "\n".join(lines)


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(
        description="Test rule-based field extraction from caselaw JSON")
    ap.add_argument("--input-dir",  type=Path, default=INPUT_DIR)
    ap.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    ap.add_argument("--file", help="Process a single file (name only)")
    ap.add_argument("--report-only", action="store_true",
                    help="Only print report, don't save extracted JSON files")
    args = ap.parse_args()

    if not args.report_only:
        args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.file:
        files = [args.input_dir / args.file]
    else:
        files = sorted(args.input_dir.glob("*.json"))

    print(f"Processing {len(files)} file(s) from {args.input_dir}\n")

    results = []
    for fp in files:
        if not fp.exists():
            print(f"  SKIP (not found): {fp.name}")
            continue
        with open(fp, "r", encoding="utf-8") as f:
            record = json.load(f)
        extracted = extract_fields(record)

        # Skip all appellate (phúc thẩm) cases
        if extracted["case_type"] == "phuc_tham":
            print(f"  SKIP (phuc_tham): {fp.name}")
            continue

        results.append(extracted)

        if not args.report_only:
            has_failure = (
                not extracted["DANH_SACH_BI_CAO"]
                or not extracted["NOI_DUNG_VU_AN"]["QUA_TRINH_DIEU_TRA"]
                or not extracted["NOI_DUNG_VU_AN"]["KET_LUAN_CAC_BEN"]
                or not extracted["NHAN_DINH_CUA_TOA_AN"]
                or not extracted.get("QUYET_DINH")
            )
            if not has_failure:
                out_path = args.output_dir / fp.name
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(extracted, f, ensure_ascii=False, indent=2)

    report = generate_report(results)
    print(report)

    report_path = args.input_dir.parent / "extraction_test_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\nReport saved to: {report_path}")

    if not args.report_only:
        print(f"Extracted JSON files saved to: {args.output_dir}")

    return 0


if __name__ == "__main__":
    sys.exit(main())