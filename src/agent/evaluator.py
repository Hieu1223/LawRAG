"""
evaluator.py
────────────
Dev-set evaluation + blended objective for the evolving harness.

Criteria per defendant (from PHAN_QUYET_CUA_TOA_SO_THAM ground truth):
  * offence_dieu  : verdict offence article (Dieu >= 100) present in prediction
  * offence_khoan : matching khoan on that article
  * offence_name  : token overlap between Toi_Danh and Pham_Toi >= 0.5

Objective (spec loop): pooled = mean criterion pass rate,
  obj = pooled + 0.5 * all_pass_rate - cost_weight * (total_tokens / 100k)
where all_pass = every defendant in the case passes dieu AND name.
"""

import re
import json
import random
from pathlib import Path
from typing import Dict, List, Optional

# fields that leak the ground-truth verdict into the reasoning payload
LEAK_FIELDS = ("PHAN_QUYET_CUA_TOA_SO_THAM", "De_Nghi_Cua_Vien_Kiem_Sat", "_usage")

_NAME_STOP = {"nguyễn", "trần", "le", "lê", "phạm", "phan", "huỳnh", "hoàng",
              "vũ", "võ", "đặng", "bùi", "đỗ", "hồ", "ngô", "is", "ông", "bà",
              "các", "anh", "chị", "thị", "van", "thi"}
_YEAR_RE = re.compile(r"(\d+)\s*(?:\([^)]*\))?\s*năm\s*tù")


def _name_tokens(name: str) -> set:
    words = re.findall(r"[A-Za-zÀ-ỹ0-9]+", (name or "").lower())
    return {w for w in words if w not in _NAME_STOP and len(w) > 1}


def offence_clauses(truth_item: dict) -> List[dict]:
    """Verdict clauses that define the offence: BLHS articles >= 100, excluding
    procedural (TTHS) references like Article 157/282 đình chỉ vụ án."""
    out = []
    for c in truth_item.get("Can_Cu_Dieu_Luat") or []:
        if not isinstance(c, dict) or not c.get("Dieu"):
            continue
        bl = str(c.get("Bo_Luat_Va_Van_Ban_Khac") or "").lower()
        if "tố tụng" in bl or ("luật khác" in bl and "hình sự" not in bl):
            continue
        if bl and "hình sự" not in bl and "blhs" not in bl:
            continue  # e.g. "Bộ luật Dân sự" 584-590 -> not an offence clause
        try:
            if int(str(c["Dieu"])) >= 100:
                out.append(c)
        except ValueError:
            continue
    return out


def ground_truth(structured: dict) -> Optional[List[dict]]:
    """Defendant-level truth from the verdict; None if the case has no usable label."""
    pq = structured.get("PHAN_QUYET_CUA_TOA_SO_THAM") or []
    out = []
    for item in pq:
        if not isinstance(item, dict):
            continue
        oc = offence_clauses(item)
        if not oc:
            continue
        m = _YEAR_RE.search(str(item.get("Phat_Tu") or ""))
        out.append({
            "Bi_Cao": item.get("Bi_Cao"),
            "offence_clauses": oc,
            "crimes": [str(x) for x in item.get("Pham_Toi") or []],
            "prison_years": int(m.group(1)) if m else None,
        })
    return out or None


def sample_tasks(structured_dir: Path, n: int, seed: int = 0,
                 split_names: Optional[set] = None) -> List[dict]:
    """Deterministic dev-set sample of cases that carry verdict ground truth.

    split_names: restrict the pool to these doc ids (e.g. the 10% validation
    split). Never pass test-split names here — test is for final evaluation."""
    files = sorted(Path(structured_dir).glob("*.json"))
    if split_names is not None:
        files = [f for f in files if f.stem in split_names]
    rng = random.Random(seed)
    pool = []
    for fp in files:
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        truth = ground_truth(data)
        if truth:
            pool.append({"doc_id": fp.stem, "path": fp, "truth": truth})
    rng.shuffle(pool)
    return pool[:n]


def leak_safe_payload(structured: dict, payload_fields: List[str]) -> dict:
    payload = {}
    for f in payload_fields:
        if any(f.startswith(leak) for leak in LEAK_FIELDS):
            continue
        cur: object = structured
        ok = True
        for part in f.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                ok = False
                break
        if ok and cur:
            payload[f] = cur
    return payload


def _match_defendant(pred_name: str, truth: List[dict]) -> Optional[dict]:
    pt = _name_tokens(pred_name)
    best, score = None, 0.0
    for t in truth:
        tt = _name_tokens(t["Bi_Cao"])
        if not tt:
            continue
        j = len(pt & tt) / max(len(pt | tt), 1)
        if j > score:
            best, score = t, j
    return best if score >= 0.5 else None


def score_case(prediction: Optional[dict], truth: List[dict]) -> dict:
    """Criterion pass/fail list for one case."""
    crits = {"offence_dieu": [], "offence_khoan": [], "offence_name": []}
    defendants = ((prediction or {}).get("prediction") or {}).get("defendants") or []
    for t in truth:
        match = next((d for d in defendants
                      if _match_defendant(str(d.get("Bi_Cao") or ""), [t])), None)
        want_dieu = {str(c.get("Dieu")) for c in t["offence_clauses"]}
        want_khoan = {str(c.get("Khoan")) for c in t["offence_clauses"] if c.get("Khoan")}
        got_dieu, got_khoan = set(), set()
        got_crimes = []
        if match:
            got_crimes.append(str(match.get("Toi_Danh") or ""))
            for c in match.get("Applied_Law_Clauses") or []:
                if str(c.get("Dieu") or "") in want_dieu:
                    got_dieu.add(str(c.get("Dieu")))
                    if c.get("Khoan"):
                        got_khoan.add(str(c["Khoan"]))
        sel = ((prediction or {}).get("legal_analysis") or {}).get("selected_offence") or {}
        if str(sel.get("Dieu") or "") in want_dieu:
            got_dieu.add(str(sel.get("Dieu")))
            if sel.get("Khoan"):
                got_khoan.add(str(sel["Khoan"]))
            got_crimes.append(str(sel.get("offence_name") or ""))

        crits["offence_dieu"].append(bool(want_dieu & got_dieu))
        crits["offence_khoan"].append(bool(want_khoan & got_khoan)) if want_khoan else None
        tt = set().union(*[_name_tokens(x) for x in t["crimes"]]) if t["crimes"] else set()
        gt: set = set()
        for x in got_crimes:
            gt |= _name_tokens(x)
        overlap = len(tt & gt) / max(len(tt | gt), 1) if tt else 0.0
        crits["offence_name"].append(overlap >= 0.5)

    flat = [v for vals in crits.values() for v in (vals or [])]
    all_pass = bool(defendants) and all(crits["offence_dieu"]) and all(crits["offence_name"]) \
        and len(defendants) >= 1 and len(truth) >= 1
    return {
        "criteria": {k: v for k, v in crits.items() if v is not None},
        "pooled": sum(flat) / len(flat) if flat else 0.0,
        "all_pass": all_pass,
    }


def objective(cases: List[dict], total_tokens: int, cost_weight: float = 0.02) -> dict:
    if not cases:
        return {"pooled": 0.0, "all_pass_rate": 0.0, "cost_penalty": 0.0, "objective": 0.0}
    pooled = sum(c["pooled"] for c in cases) / len(cases)
    apr = sum(1 for c in cases if c["all_pass"]) / len(cases)
    penalty = cost_weight * (total_tokens / 100_000)
    return {
        "pooled": round(pooled, 4),
        "all_pass_rate": round(apr, 4),
        "cost_penalty": round(penalty, 4),
        "objective": round(pooled + 0.5 * apr - penalty, 4),
    }
