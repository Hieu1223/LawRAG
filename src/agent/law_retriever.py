"""
law_retriever.py
────────────────
Deterministic BLHS clause lookup over data/raw_law.json (spec 4.4.2b).
Normalizes flexible references ("174-4-a", "51.2", "Điều 174 khoản 4 điểm a")
and returns structured dictionaries, never plain strings.

raw_law.json expected shape:
{
  "174": {
    "name": "Tội lừa đảo chiếm đoạt tài sản",
    "text": "optional article intro",
    "khoans": {
      "4": {"text": "Phạm tội thuộc một trong các trường hợp...",
             "diems": {"a": "Chiếm đoạt tài sản trị giá 500.000.000 đồng..."}}
    }
  }
}
"""

import re
import json
from pathlib import Path
from typing import Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_LAW_JSON = BASE_DIR / "data" / "raw_law.json"

MANDATORY_SUPPORTING = ["38", "50", "51", "52", "53", "54", "55", "56", "57", "58", "65", "47"]

# keyword -> extra supporting articles (spec: rule-based additions)
KEYWORD_SUPPORTING = [
    ((u"bồi thường", u"khắc phục", u"thiệt hại"), ["58", "48"]),
    ((u"tịch thu", u"vật chứng", u"tang vat"), ["47", "106"]),
    ((u"pháp nhân", u"thương mại"), ["75", "76", "77", "78"]),
    ((u"người chưa thành niên", u"chưa đủ 18", u"từ đủ 14"), ["90", "91", "98", "101"]),
    ((u"tạm giữ", u"tạm giam", u"bắt"), ["119", "309"]),
]

_SIG_RE = re.compile(r"^(\d+)(?:[-._/ ]+(\d+))?(?:[-._/ ]+([a-zA-Z]))?$")


def normalize_query(query: str) -> Optional[str]:
    """Return "dieu-khoan-diem" (missing parts dropped) or None."""
    if not query:
        return None
    q = query.strip()
    m = _SIG_RE.match(q)
    if m:
        return "-".join(p for p in m.groups() if p)
    ql = q.lower()
    d = re.search(r"(?:điều|article|đ\.?|d\.?)\s*(\d+)", ql)
    if not d:
        return None
    parts = [d.group(1)]
    k = re.search(r"(?:khoản|khoan|k\.?)\s*(\d+)", ql)
    if k:
        parts.append(k.group(1))
    di = re.search(r"(?:điểm|diem|đ\.|d\.)\s*([a-z])(?![a-z0-9])", ql)
    if di:
        parts.append(di.group(1))
    return "-".join(parts)


class LawClauseRetriever:
    def __init__(self, law_path: Path = DEFAULT_LAW_JSON):
        self.law_path = Path(law_path)
        self.law: Dict[str, dict] = {}
        self.loaded = False
        if self.law_path.exists():
            self.law = json.loads(self.law_path.read_text(encoding="utf-8"))
            self.loaded = True

    def retrieve(self, query: str) -> dict:
        normalized = normalize_query(query)
        result = {
            "query": query,
            "normalized": normalized,
            "found": False,
            "level": None,
            "text": None,
            "dieu": None,
            "khoan": None,
            "diem": None,
        }
        if not normalized:
            result["error"] = "unparseable_reference"
            return result
        parts = normalized.split("-")
        dieu, khoan, diem = (parts + [None, None, None])[:3]
        result["dieu"] = dieu
        article = self.law.get(str(dieu))
        if not self.loaded or not article:
            result["error"] = "law_source_unavailable" if not self.loaded else "article_not_found"
            return result

        lines = [f"[dieu {dieu}] {article.get('name', '')}"]
        if article.get("text"):
            lines.append(article["text"].strip())
        result["level"] = "dieu"

        khoans = article.get("khoans") or {}
        if khoan:
            k = khoans.get(str(khoan)) or khoans.get(self._vn_num(str(khoan)))
            if k is None:
                result["error"] = "khoan_not_found"
                return result
            result["level"] = "khoan"
            result["khoan"] = khoan
            if k.get("text"):
                lines.append(f"[khoan {khoan}] {k['text'].strip()}")
            diems = k.get("diems") or {}
            if diem:
                d = diems.get(str(diem).lower())
                if d is None:
                    result["error"] = "diem_not_found"
                    return result
                result["level"] = "diem"
                result["diem"] = diem
                lines.append(f"[diem {diem}] {d.strip()}")
            else:
                for dk, dv in diems.items():
                    lines.append(f"[diem {dk}] {dv.strip()}")
        else:
            for kk, kv in khoans.items():
                if kv.get("text"):
                    lines.append(f"[khoan {kk}] {kv['text'].strip()}")
                for dk, dv in (kv.get("diems") or {}).items():
                    lines.append(f"[diem {dk}] {dv.strip()}")

        result["found"] = True
        result["text"] = "\n".join(lines)
        return result

    @staticmethod
    def _vn_num(n: str) -> str:
        return n.replace(".", "")

    def retrieve_many(self, queries: List[str]) -> List[dict]:
        return [self.retrieve(q) for q in queries]

    def supporting_articles(self, case_text: str) -> List[str]:
        """Mandatory set plus keyword-rule additions, deduplicated, order kept."""
        extra: List[str] = []
        low = (case_text or "").lower()
        for keywords, articles in KEYWORD_SUPPORTING:
            if any(k in low for k in keywords):
                extra.extend(articles)
        out: List[str] = []
        for a in MANDATORY_SUPPORTING + extra:
            if a not in out:
                out.append(a)
        return out
