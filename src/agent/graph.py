"""
graph.py
────────
LangGraph implementation of the three-stage ReasonAct pipeline (spec 4.4.2):

  load_case ─▶ extract_facts ─▶ retrieve_law ─▶ legal_analysis ─┐
                     ▲                (additional_law_queries     │
                     │                 loop, bounded by           │
                     └────────────────max_additional_law_rounds)──┘
  legal_analysis ─▶ backfill_supporting ─▶ retrieve_precedents ─▶ synthesize ─▶ END

Stage 1: facts + 2-5 BLHS candidates + atomic mitigation/aggravation factors.
Stage 2: deterministic clause retrieval + legal analysis (offence, bracket,
         supporting-article assessments).
Stage 3: precedent retrieval ONLY after the article is selected — similar-case
         reranking + per-sentence sentencing calibration — then final synthesis.
"""

import json
from pathlib import Path
from typing import Annotated, Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, StateGraph

from . import prompts
from .law_retriever import LawClauseRetriever, normalize_query
from .llm import ask_json, embed_query
from .schemas import (ReasonActAnalysisOutput, ReasonActFinalOutput,
                      ReasonActLegalAnalysis)
from .vector_store import EmbeddingStore

# default reasoning field subset (configurable via CaseConfig)
DEFAULT_PAYLOAD_FIELDS = ["THONG_TIN_CHUNG.Thong_Tin_Bi_Cao", "NOI_DUNG_VU_AN"]
DEFAULT_QUERY_FIELDS = ["NOI_DUNG_VU_AN", "NHAN_DINH_CUA_TOA_AN",
                        "De_Nghi_Cua_Vien_Kiem_Sat"]


def _get_path(data: dict, dotted: str) -> Any:
    cur = data
    for part in dotted.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(part)
    return cur


class ReasonActState(TypedDict, total=False):
    doc_id: str
    case_payload: Dict[str, Any]          # {field_path: value}
    analysis: Optional[Dict[str, Any]]    # ReasonActAnalysisOutput dump
    law_queries: List[str]                # all normalized signatures fetched so far
    offense_articles: List[dict]          # retrieved clause records
    supporting_articles: List[dict]
    legal_analysis: Optional[Dict[str, Any]]  # ReasonActLegalAnalysis dump
    additional_round: int
    similar_cases: List[dict]
    calibration_cases: List[dict]
    final_output: Optional[Dict[str, Any]]
    usage_log: Annotated[List[dict], lambda a, b: list(a) + list(b)]
    errors: Annotated[List[str], lambda a, b: list(a) + list(b)]


def build_agent(store: EmbeddingStore, retriever: LawClauseRetriever,
                chain: Optional[List[tuple]] = None,
                max_additional_law_rounds: int = 1,
                query_fields: Optional[List[str]] = None,
                instructions: Optional[Dict[str, str]] = None):
    """Compile the ReasonAct graph with its runtime dependencies.

    instructions: {"analysis": ..., "legal_analysis": ..., "final": ...} stage
    system-prompt overrides (the evolving part of the harness). Graph structure,
    tools, retrievers and schemas are fixed regardless of instructions.
    """
    q_fields = query_fields or DEFAULT_QUERY_FIELDS
    instr = {**{"analysis": prompts.STAGE1_SYSTEM,
                "legal_analysis": prompts.STAGE2_SYSTEM,
                "final": prompts.FINAL_SYSTEM},
             **(instructions or {})}

    # ── nodes ────────────────────────────────────────────────────────────

    def load_case(state: ReasonActState) -> dict:
        # case_payload is prepared upstream (run_case) so callers can override
        # field subsets from the CLI; nothing to do here but validate.
        if not state.get("case_payload"):
            return {"errors": ["load_case: empty case_payload"]}
        return {}

    def extract_facts(state: ReasonActState) -> dict:
        payload = prompts.build_stage1_payload(
            state["doc_id"], state["case_payload"],
            {"payload_fields": list(state["case_payload"].keys())},
        )
        obj, usage = ask_json(instr["analysis"], payload, ReasonActAnalysisOutput, chain=chain)
        return {"analysis": obj.model_dump(), "usage_log": [{"stage": "analysis", **usage}]}

    def retrieve_law(state: ReasonActState) -> dict:
        seen = set(state.get("law_queries") or [])
        offense_articles, supporting_articles = [], []

        # offence candidates (plus any additional queries from the prior round)
        pending = [c.get("search_query") or f"{c.get('Dieu', '')}-{c.get('Khoan') or ''}-{c.get('Diem') or ''}".rstrip("-")
                   for c in (state["analysis"] or {}).get("candidates", [])]
        pending += list((state.get("legal_analysis") or {}).get("additional_law_queries") or [])
        sig = lambda q: normalize_query(q) or q.strip("-")
        pending = [q for q in pending if q and sig(q) and sig(q) not in seen]
        for q in pending:
            rec = retriever.retrieve(q)
            seen.add(sig(q))
            if rec["found"]:
                offense_articles.append(rec)

        # supporting articles: mandatory set + keyword rules, fetched once
        case_text = json.dumps(state["case_payload"], ensure_ascii=False)
        for art in retriever.supporting_articles(case_text):
            if art in seen:
                continue
            rec = retriever.retrieve(art)
            seen.add(art)
            supporting_articles.append(rec)

        prev_offense = state.get("offense_articles") or []
        prev_support = state.get("supporting_articles") or []
        return {
            "law_queries": sorted(seen),
            "offense_articles": prev_offense + offense_articles,
            "supporting_articles": prev_support + supporting_articles,
        }

    def legal_analysis(state: ReasonActState) -> dict:
        payload = prompts.build_stage2_payload(
            state["analysis"] or {},
            state.get("offense_articles") or [],
            state.get("supporting_articles") or [],
        )
        obj, usage = ask_json(instr["legal_analysis"], payload, ReasonActLegalAnalysis, chain=chain)
        round_no = state.get("additional_round", 0)
        if obj.additional_law_queries:
            round_no += 1
        return {
            "legal_analysis": obj.model_dump(),
            "additional_round": round_no,
            "usage_log": [{"stage": "legal_analysis", **usage}],
        }

    def route_after_analysis(state: ReasonActState) -> str:
        la = state.get("legal_analysis") or {}
        wants_more = bool(la.get("additional_law_queries"))
        if wants_more and state.get("additional_round", 0) <= max_additional_law_rounds:
            return "retrieve_law"  # deterministic fetch of only the new signatures, then rerun
        return "backfill_supporting"

    def backfill_supporting(state: ReasonActState) -> dict:
        la = dict(state.get("legal_analysis") or {})
        assessed = {str(a.get("article")) for a in la.get("supporting_article_assessments") or []}
        retrieved_ok = {r["dieu"] for r in state.get("supporting_articles") or [] if r.get("found")}
        filled = list(la.get("supporting_article_assessments") or [])
        for art in retriever.supporting_articles(""):  # mandatory set
            if art not in assessed:
                filled.append({
                    "article": art,
                    "status": "fact_dependent" if art in retrieved_ok else "not_retrieved",
                    "factual_trigger": None,
                    "explanation": "Backfilled by rule-based check to cover the mandatory article set.",
                })
        la["supporting_article_assessments"] = filled
        # bump round when leaving the loop
        if la.get("additional_law_queries"):
            la["additional_law_queries"] = []
        return {"legal_analysis": la, "additional_round": state.get("additional_round", 0) + 1}

    def retrieve_precedents(state: ReasonActState) -> dict:
        selected = (state.get("legal_analysis") or {}).get("selected_offence") or {}
        selected_dieu = str(selected.get("Dieu")) if selected.get("Dieu") else None

        query_text = " ".join(
            json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v
            for v in (state["case_payload"].get(f) for f in q_fields)
            if v
        )[:4000] or state["doc_id"]

        qvec = embed_query(query_text)
        similar = store.similar_cases(qvec, selected_dieu, query_text=query_text,
                                      exclude_doc=state["doc_id"])

        # finer-granularity calibration: one query per atomic factor sentence
        analysis = state.get("analysis") or {}
        sentences = (analysis.get("mitigation_factors") or []) + (analysis.get("aggravation_factors") or [])
        calibration = []
        for s in sentences[:12]:
            calibration.extend(store.calibrate_sentence(embed_query(s), k=2))
        return {"similar_cases": similar, "calibration_cases": calibration[:10]}

    def synthesize(state: ReasonActState) -> dict:
        payload = prompts.build_final_payload(
            state["case_payload"],
            state.get("legal_analysis") or {},
            state.get("offense_articles") or [],
            state.get("supporting_articles") or [],
            state.get("similar_cases") or [],
            state.get("calibration_cases") or [],
        )
        obj, usage = ask_json(instr["final"], payload, ReasonActFinalOutput, chain=chain)
        # legal_analysis trace is owned by the controller, not the model echo
        merged = obj.model_dump()
        merged["legal_analysis"] = state.get("legal_analysis")
        return {"final_output": merged, "usage_log": [{"stage": "final", **usage}]}

    # ── graph ────────────────────────────────────────────────────────────

    g = StateGraph(ReasonActState)
    g.add_node("load_case", load_case)
    g.add_node("extract_facts", extract_facts)
    g.add_node("retrieve_law", retrieve_law)
    g.add_node("legal_analysis", legal_analysis)
    g.add_node("backfill_supporting", backfill_supporting)
    g.add_node("retrieve_precedents", retrieve_precedents)
    g.add_node("synthesize", synthesize)

    g.add_edge("__start__", "load_case")
    g.add_edge("load_case", "extract_facts")
    g.add_edge("extract_facts", "retrieve_law")
    g.add_edge("retrieve_law", "legal_analysis")
    g.add_conditional_edges("legal_analysis", route_after_analysis,
                            {"retrieve_law": "retrieve_law",
                             "backfill_supporting": "backfill_supporting"})
    g.add_edge("backfill_supporting", "retrieve_precedents")
    g.add_edge("retrieve_precedents", "synthesize")
    g.add_edge("synthesize", END)
    return g.compile()


def run_case(agent, doc_id: str, structured_path: Path,
             payload_fields: Optional[List[str]] = None) -> dict:
    """Prepare the case payload from a structured_json file and invoke the graph."""
    data = json.loads(Path(structured_path).read_text(encoding="utf-8"))
    fields = payload_fields or DEFAULT_PAYLOAD_FIELDS
    payload = {}
    for f in fields:
        v = _get_path(data, f)
        if v:
            payload[f] = v
    if not payload:  # fall back to whole doc minus usage metadata
        payload = {k: v for k, v in data.items() if k != "_usage"}
    init: ReasonActState = {
        "doc_id": doc_id,
        "case_payload": payload,
        "law_queries": [],
        "additional_round": 0,
        "usage_log": [],
        "errors": [],
    }
    return agent.invoke(init)
