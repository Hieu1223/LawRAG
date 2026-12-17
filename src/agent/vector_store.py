"""
vector_store.py
───────────────
In-memory vector index over work_dir/embed/*.json (field-level embeddings
produced by src/embed/embed_fields_nim.py), joined with the source
work_dir/structured_json records for ground-truth labels.

Two retrievals per spec 4.4.2c:
  * similar_cases(): broad vector search -> drop non-case rows -> filter by
    stored BLHS article label -> dedup by doc id -> rerank (vector sim +
    lexical overlap + prison-sentence presence) -> top-k compact summaries.
  * calibrate_sentence(): per-atomic-factor sentence queries, restricted to
    verdict-related fields. The embedded verdict proxies here are
    "de_nghi_vien_kiem_sat" (historical prosecution proposals) and
    "nhan_dinh" (court-recognized factors); results map back to
    defendant-level verdict records from structured_json.
"""

import re
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

BASE_DIR = Path(__file__).resolve() .parents[2]
WORK_DIR = BASE_DIR / "work_dir"
EMBED_DIR = WORK_DIR / "embed"
STRUCTURED_DIR = WORK_DIR / "structured_json"

# Fields whose chunks count as case substance for similar-case search.
CASE_FIELDS = ("noi_dung", "nhan_dinh", "de_nghi_vien_kiem_sat", "pham_toi")
# Fields accepted for sentencing-calibration lookups.
CALIBRATION_FIELDS = ("de_nghi_vien_kiem_sat", "nhan_dinh")

_PRISON_RE = re.compile(r"(năm tù|tháng tù|chung thân|tù có thời hạn|\btù\b)", re.IGNORECASE)
_DIEU_RE = re.compile(r"(?:điều|article)\s+(\d+)", re.IGNORECASE)
_WORD_RE = re.compile(r"[a-zà-ỹ0-9]+", re.UNICODE)


def _tokens(text: str) -> set:
    return {w for w in _WORD_RE.findall((text or "").lower()) if len(w) > 2}


class Chunk:
    __slots__ = ("doc_id", "field", "key", "text", "vector", "labels", "has_prison",
                 "is_case", "tokens")

    def __init__(self, doc_id, field, key, text, vector, labels, has_prison, is_case):
        self.doc_id = doc_id
        self.field = field
        self.key = key
        self.text = text
        self.vector = vector
        self.labels = labels
        self.has_prison = has_prison
        self.is_case = is_case
        self.tokens = _tokens(text)


class EmbeddingStore:
    def __init__(self, embed_dir: Path = EMBED_DIR, structured_dir: Path = STRUCTURED_DIR,
                 allowed_docs: Optional[set] = None):
        self.embed_dir = Path(embed_dir)
        self.structured_dir = Path(structured_dir)
        # When set, only chunks from these doc ids (file stem or ma_ban_an) are indexed.
        self.allowed_docs = allowed_docs
        self.chunks: List[Chunk] = []
        self.matrix: Optional[np.ndarray] = None
        self.doc_verdicts: Dict[str, dict] = {}  # doc_id -> structured record

    def load(self) -> "EmbeddingStore":
        records = []
        for fp in sorted(self.embed_dir.glob("*.json")):
            emb = json.loads(fp.read_text(encoding="utf-8"))
            doc_id = emb.get("ma_ban_an") or fp.stem
            if self.allowed_docs is not None and fp.stem not in self.allowed_docs \
                    and doc_id not in self.allowed_docs:
                continue
            src = self.structured_dir / emb.get("filename", fp.name)
            truth = json.loads(src.read_text(encoding="utf-8")) if src.exists() else {}
            labels = self._ground_truth_labels(truth)
            has_prison = self._has_prison(truth)
            is_case = bool(self._defendants(truth))
            self.doc_verdicts[doc_id] = truth
            for field, entries in (emb.get("fields") or {}).items():
                for e in entries:
                    if e.get("vector"):
                        records.append(Chunk(doc_id, field, e.get("key", ""), e.get("text", ""),
                                             e["vector"], labels, has_prison, is_case))
        self.chunks = records
        if records:
            m = np.asarray([c.vector for c in records], dtype=np.float32)
            norms = np.linalg.norm(m, axis=1, keepdims=True)
            self.matrix = m / np.where(norms == 0, 1, norms)
        return self

    @staticmethod
    def _defendants(truth: dict) -> List[dict]:
        return ((truth.get("THONG_TIN_CHUNG") or {}).get("Thong_Tin_Bi_Cao")) or []

    @staticmethod
    def _ground_truth_labels(truth: dict) -> set:
        labels = set()
        for section in ("PHAN_QUYET_CUA_TOA_SO_THAM", "De_Nghi_Cua_Vien_Kiem_Sat"):
            for item in truth.get(section) or []:
                if not isinstance(item, dict):
                    continue
                for clause in item.get("Can_Cu_Dieu_Luat") or []:
                    if isinstance(clause, dict) and clause.get("Dieu"):
                        labels.add(str(clause["Dieu"]).strip())
                for pt in item.get("Pham_Toi") or []:
                    labels.update(_DIEU_RE.findall(str(pt)))
        return {l for l in labels if l}

    @staticmethod
    def _has_prison(truth: dict) -> bool:
        return bool(_PRISON_RE.search(json.dumps(truth.get("PHAN_QUYET_CUA_TOA_SO_THAM") or [],
                                                 ensure_ascii=False)))

    # ── core search ──────────────────────────────────────────────────────

    def _ranked(self, qvec: List[float], fields: tuple, limit: int):
        if self.matrix is None:
            return []
        q = np.asarray(qvec, dtype=np.float32)
        q /= max(np.linalg.norm(q), 1e-9)
        sims = self.matrix @ q
        order = np.argsort(-sims)
        out = []
        for idx in order:
            c = self.chunks[int(idx)]
            if c.field not in fields:
                continue
            out.append((c, float(sims[int(idx)])))
            if len(out) >= limit:
                break
        return out

    # ── stage 3a: similar cases ──────────────────────────────────────────

    def similar_cases(self, qvec: List[float], selected_dieu: Optional[str],
                      query_text: str = "", broad: int = 64, top_k: int = 5,
                      exclude_doc: Optional[str] = None) -> List[dict]:
        hits = self._ranked(qvec, CASE_FIELDS, broad)
        scored = []
        best_by_doc: Dict[str, tuple] = {}
        for c, sim in hits:
            if not c.is_case:
                continue  # remove non-case rows
            if exclude_doc and c.doc_id == exclude_doc:
                continue
            if selected_dieu and c.labels and selected_dieu not in c.labels:
                continue  # ground-truth labels must contain the selected article
            prev = best_by_doc.get(c.doc_id)
            if prev is None or sim > prev[1]:
                best_by_doc[c.doc_id] = (c, sim)
        qt = _tokens(query_text)
        for doc_id, (c, sim) in best_by_doc.items():
            overlap = len(qt & c.tokens) / max(len(qt | c.tokens), 1)
            score = 0.7 * sim + 0.2 * overlap + (0.1 if c.has_prison else 0.0)
            scored.append((score, doc_id, c, sim))
        scored.sort(key=lambda x: -x[0])

        results = []
        for score, doc_id, c, sim in scored[:top_k]:
            truth = self.doc_verdicts.get(doc_id, {})
            results.append({
                "doc_id": doc_id,
                "score": round(score, 4),
                "similarity": round(sim, 4),
                "matched_field": c.field,
                "labels": sorted(c.labels),
                "summary": c.text[:600],
                "verdicts": self._defendant_verdicts(truth),
            })
        return results

    # ── stage 3b: sentencing calibration ─────────────────────────────────

    def calibrate_sentence(self, qvec: List[float], k: int = 3) -> List[dict]:
        seen = set()
        out = []
        for c, sim in self._ranked(qvec, CALIBRATION_FIELDS, k * 4):
            doc_id = c.doc_id
            if doc_id in seen:
                continue
            seen.add(doc_id)
            truth = self.doc_verdicts.get(doc_id, {})
            out.append({
                "doc_id": doc_id,
                "similarity": round(sim, 4),
                "field": c.field,
                "evidence_text": c.text[:400],
                "verdicts": self._defendant_verdicts(truth),
            })
            if len(out) >= k:
                break
        return out

    @staticmethod
    def _defendant_verdicts(truth: dict) -> List[dict]:
        out = []
        for item in truth.get("PHAN_QUYET_CUA_TOA_SO_THAM") or []:
            if not isinstance(item, dict):
                continue
            out.append({
                "Bi_Cao": item.get("Bi_Cao"),
                "Pham_Toi": item.get("Pham_Toi"),
                "Can_Cu_Dieu_Luat": [
                    f"{c.get('Dieu', '')}-{c.get('Khoan', '')}-{c.get('Diem', '')}".strip("-")
                    for c in item.get("Can_Cu_Dieu_Luat") or [] if isinstance(c, dict)
                ],
            })
        return out
