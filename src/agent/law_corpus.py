"""
law_corpus.py
─────────────
LawClauseRetriever backed by the case corpus itself (work_dir/structured_json)
instead of a separate raw_law.json. Each BLHS clause is reconstructed from
how courts actually applied it across all extracted judgments:

  * offence clauses (Dieu >= 100): offence names from Pham_Toi, the
    khoan/diem combinations actually invoked, observed imprisonment terms.
  * general-part clauses (38, 47, 50-58, 65 ...): the factual circumstances
    cited with them, parsed from Giam_nhe / Tang_nang / Hinh_Phat_Bo_Sung.

Identical interface to LawClauseRetriever.retrieve(): returns the same
dict shape (query, normalized, found, level, text, dieu, khoan, diem), so
graph/evolve use it unchanged.
"""

import re
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .law_retriever import MANDATORY_SUPPORTING, KEYWORD_SUPPORTING, normalize_query

BASE_DIR = Path(__file__).resolve().parents[2]
STRUCTURED_DIR = BASE_DIR / "work_dir" / "structured_json"

# "điểm a, b khoản 3 điều 173" / "khoản 1 điều 51" / "điều 38"
_REF_RE = re.compile(
    r"(?:điểm\s+((?:[a-z0-9]\s*,?\s*)+?[a-z0-9]))?\s*"
    r"(?:khoản\s+((?:\d+\s*,?\s*)+?\d+))?\s*"
    r"(?:điều|article)\s+(\d{1,4})",
    re.IGNORECASE,
)
_NAME_STOP = {"bộ", "luật", "hình", "sự", "blhs", "và", "của", "người"}
_MONTH_RE = re.compile(r"(\d+)\s*năm\s*tù", re.IGNORECASE)
_DAY_RE = re.compile(r"(\d+)\s*(?:cái|months?)?\s*?(?:ngày)?\s*tạm\s*giữ", re.IGNORECASE)


def parse_refs(text: str) -> List[Tuple[str, Optional[str], Optional[str]]]:
    """Extract (dieu, khoan, diem) triples from Vietnamese clause prose."""
    if not text:
        return []
    out = []
    for m in _REF_RE.finditer(text):
        diems_raw, khoans_raw, dieu = m.groups()
        diems = [d.strip() for d in diems_raw.split(",")] if diems_raw else [None]
        khoans = [k.strip() for k in khoans_raw.split(",")] if khoans_raw else [None]
        for k in khoans:
            for d in diems:
                out.append((dieu, k, d))
    return out


def _months_from(phat_tu: str) -> Optional[int]:
    if not phat_tu:
        return None
    m = _MONTH_RE.search(str(phat_tu))
    return int(m.group(1)) * 12 if m else None


class CorpusLawRetriever:
    def __init__(self, corpus_dir: Path = STRUCTURED_DIR, allowed_docs: Optional[set] = None):
        self.corpus_dir = Path(corpus_dir)
        # When set, only case files in this split contribute clause evidence.
        self.allowed_docs = allowed_docs
        # signature levels: dieu -> {dieu}; dieu-khoan; dieu-khoan-diem
        self.offence_names: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.facts: Dict[str, List[Tuple[str, str]]] = defaultdict(list)   # sig -> [(doc_id, circumstance)]
        self.sentences: Dict[str, List[int]] = defaultdict(list)           # sig -> months
        self.usage: Dict[str, int] = defaultdict(int)
        self.khoan_tree: Dict[str, Dict[str, set]] = defaultdict(lambda: defaultdict(set))
        self.loaded = False
        self._build()

    # ── corpus construction ──────────────────────────────────────────────

    def _build(self) -> None:
        if not self.corpus_dir.exists():
            return
        for fp in sorted(self.corpus_dir.glob("*.json")):
            if self.allowed_docs is not None and fp.stem not in self.allowed_docs:
                continue
            try:
                data = json.loads(fp.read_text(encoding="utf-8"))
            except Exception:
                continue
            doc = fp.stem
            for section in ("PHAN_QUYET_CUA_TOA_SO_THAM", "De_Nghi_Cua_Vien_Kiem_Sat"):
                for item in data.get(section) or []:
                    if not isinstance(item, dict):
                        continue
                    self._ingest_item(doc, item, verdict=(section == "PHAN_QUYET_CUA_TOA_SO_THAM"))
            # cite clauses appearing in narrative sections for general-part facts
            nd = data.get("NHAN_DINH_CUA_TOA_AN")
            blocks = ([v for v in nd.values() if isinstance(v, str)] if isinstance(nd, dict)
                      else [nd] if isinstance(nd, str) else [])
            for b in blocks:
                for dieu, k, d in parse_refs(b):
                    sig = self._sig(dieu, k, d)
                    if sig:
                        self.usage[sig] += 1
        self.loaded = True

    @staticmethod
    def _sig(dieu: str, khoan: Optional[str], diem: Optional[str]) -> Optional[str]:
        if not dieu or not dieu.isdigit():
            return None
        return "-".join(p for p in (dieu, khoan, diem) if p)

    def _ingest_item(self, doc: str, item: dict, verdict: bool) -> None:
        crimes = [str(c) for c in item.get("Pham_Toi") or []]
        months = _months_from(item.get("Phat_Tu")) if verdict else None
        for c in item.get("Can_Cu_Dieu_Luat") or []:
            if not isinstance(c, dict) or not c.get("Dieu"):
                continue
            dieu = str(c["Dieu"]).strip()
            khoan = str(c["Khoan"]).strip() if c.get("Khoan") else None
            diem = str(c["Diem"]).strip().lower() if c.get("Diem") else None
            self.usage[dieu] += 1
            if khoan:
                self.usage[f"{dieu}-{khoan}"] += 1
                self.khoan_tree[dieu][khoan].add(diem or "")
            if diem and khoan:
                self.usage[f"{dieu}-{khoan}-{diem}"] += 1
            try:
                is_offence = int(dieu) >= 100
            except ValueError:
                is_offence = False
            if is_offence and crimes:
                for name in crimes:
                    self.offence_names[dieu][name.lower()] += 1
                if months:
                    self.sentences[dieu].append(months)

        # circumstance text -> general-part clause signatures
        for field in ("Giam_nhe", "Tang_nang", "Hinh_Phat_Bo_Sung", "Trach_Nhiem_Dan_Su"):
            text = str(item.get(field) or "")
            if not text:
                continue
            for dieu, k, d in parse_refs(text):
                sig = self._sig(dieu, k, d)
                if sig and len(self.facts[sig]) < 40:
                    self.facts[sig].append((doc, text[:300]))
        # offence clause ↔ circumstance via Pham_Toi sentence for dieu>=100 refs
        for dieu, k, d in parse_refs(" ".join(crimes)):
            sig = self._sig(dieu, k, d)
            if sig and months:
                self.sentences[sig].append(months)

    # ── retrieval (same shape as LawClauseRetriever) ─────────────────────

    def retrieve(self, query: str) -> dict:
        normalized = normalize_query(query)
        result = {"query": query, "normalized": normalized, "found": False,
                  "level": None, "text": None, "dieu": None, "khoan": None, "diem": None}
        if not normalized or not self.loaded:
            result["error"] = "corpus_unavailable" if not self.loaded else "unparseable_reference"
            return result
        parts = normalized.split("-")
        dieu = parts[0]
        if dieu not in self.usage:
            result["error"] = "clause_never_invoked_in_corpus"
            return result

        sig, level = dieu, "dieu"
        if len(parts) > 1 and f"{dieu}-{parts[1]}" in self.usage:
            sig, level = f"{dieu}-{parts[1]}", "khoan"
        if len(parts) > 2:
            full = f"{dieu}-{'-'.join(parts[1:])}"
            if full in self.usage or full in self.facts:
                sig, level = full, "diem"
                result["diem"] = parts[2]
        result["dieu"] = dieu
        if level in ("khoan", "diem"):
            result["khoan"] = parts[1]
        result["level"] = level
        result["found"] = True
        result["text"] = self._render(sig, level, dieu, parts)
        return result

    def _render(self, sig: str, level: str, dieu: str, parts: List[str]) -> str:
        lines = [f"[BLHS dieu {dieu}]" + (f" [khoan {parts[1]}]" if level != "dieu" and len(parts) > 1 else "")
                 + (f" [diem {parts[-1]}]" if level == "diem" else "")]
        names = sorted(self.offence_names.get(dieu, {}).items(), key=lambda kv: -kv[1])[:3]
        if names:
            lines.append("Tội danh: " + "; ".join(f"{n} ({c})" for n, c in names))
        if level == "dieu" and self.khoan_tree.get(dieu):
            kt = ", ".join(f"khoản {k} ({len(v)} điểm)" for k, v in
                           sorted(self.khoan_tree[dieu].items())[:8])
            lines.append("Áp dụng thực tế: " + kt)
        months = self.sentences.get(dieu, [])[:200]
        if months:
            lines.append("Mức án (tháng tù) đã ghi nhận: " + ", ".join(map(str, sorted(set(months))[:12])))
        facts = self.facts.get(sig) or self.facts.get(dieu) or []
        for doc, fact in facts[:3]:
            lines.append(f"Tình tiết áp dụng: {fact.strip()} [{doc}]")
        lines.append(f"Liên kết trong corpus: {self.usage[sig]} lượt áp dụng.")
        return "\n".join(lines)

    def retrieve_many(self, queries: List[str]) -> List[dict]:
        return [self.retrieve(q) for q in queries]

    def supporting_articles(self, case_text: str) -> List[str]:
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
