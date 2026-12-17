#!/usr/bin/env python
"""
run.py
──────
CLI for the ReasonAct LangGraph agent.

    python src/agent/run.py --file "02_08102025_Nguyen_Van_H.json"
    python src/agent/run.py --limit 3 --out work_dir/agent_output
    python src/agent/run.py --file X.json --provider nim --model nvidia/nemotron-3.5-super-vl-120b-a12b

Provider chain defaults to the credential sources available:
GOOGLE_API_KEY (aistudio), OPENROUTER_API_KEY (openrouter), env/nim.txt (nim),
in the spec's fallback order. Output per case:
work_dir/agent_output/{doc_id}.json with the final prediction, the full
reasoning trace, and the usage records of every LLM call.
"""

import os
import sys
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.agent.graph import build_agent, run_case  # noqa: E402
from src.agent.law_corpus import CorpusLawRetriever  # noqa: E402
from src.agent.law_retriever import DEFAULT_LAW_JSON, LawClauseRetriever  # noqa: E402
from src.agent.llm import DEFAULT_CHAIN, load_nim_keys  # noqa: E402
from src.agent.splits import load as load_splits  # noqa: E402
from src.agent.vector_store import EMBED_DIR, STRUCTURED_DIR, EmbeddingStore  # noqa: E402

BASE_DIR = Path(__file__).resolve().parents[2]


def available_chain() -> list:
    spec_order = []
    for provider, model in DEFAULT_CHAIN:
        has_key = bool(os.environ.get("GOOGLE_API_KEY" if provider == "aistudio"
                                      else "OPENROUTER_API_KEY" if provider == "openrouter"
                                      else "")) or (provider == "nim" and load_nim_keys())
        if has_key:
            spec_order.append((provider, model))
    return spec_order or DEFAULT_CHAIN[:1]


def main() -> int:
    ap = argparse.ArgumentParser(description="ReasonAct LangGraph agent over embedded case fields")
    ap.add_argument("--file", help="structured_json file name (single case)")
    ap.add_argument("--limit", type=int, help="Process first N structured_json files")
    ap.add_argument("--payload-fields", nargs="+",
                    help="Case-JSON field paths for the reasoning payload")
    ap.add_argument("--query-fields", nargs="+",
                    help="Field paths concatenated for the vector-retrieval query")
    ap.add_argument("--provider", help="Force a single provider (nim|aistudio|openrouter)")
    ap.add_argument("--model", help="Model for --provider (NIM default: nemotron super)")
    ap.add_argument("--law-json", type=Path, default=DEFAULT_LAW_JSON)
    ap.add_argument("--embed-dir", type=Path, default=EMBED_DIR)
    ap.add_argument("--structured-dir", type=Path, default=STRUCTURED_DIR)
    ap.add_argument("--out", type=Path, default=BASE_DIR / "work_dir" / "agent_output")
    ap.add_argument("--max-law-rounds", type=int, default=1)
    ap.add_argument("--harness", default="best",
                    help="Instruction set: 'best' (evolved), 'baseline', or a version int e.g. 'v2'")
    ap.add_argument("--split", choices=["train", "val", "test"],
                    help="With --limit: draw files from this split instead of all cases")
    ap.add_argument("--no-split-guard", action="store_true",
                    help="Index/retrieve ALL cases and mine law from ALL files (default: train split only)")
    args = ap.parse_args()

    from src.agent import instructions as instr_store
    if args.harness == "baseline":
        instr_store.init_baseline()
        harness = instr_store.load_version(0)
    elif args.harness == "best":
        harness = instr_store.load_best() or instr_store.init_baseline()
    else:
        harness = instr_store.load_version(int(args.harness.lstrip("vV")))
    print(f"Harness: v{harness['version']} ({harness.get('mechanism')})")

    chain = [(args.provider, args.model)] if args.provider else available_chain()
    print(f"Provider chain: {chain}")
    allowed = None
    if not args.no_split_guard:
        allowed = set(load_splits()["train"])
        print(f"Split guard ON: retrieval + law corpus limited to train split "
              f"({len(allowed)} cases; val/test held out).")
    if args.law_json.exists():
        retriever = LawClauseRetriever(args.law_json)
        print(f"Law source: {args.law_json}")
    else:
        print(f"Building corpus law index from {args.structured_dir} ...")
        retriever = CorpusLawRetriever(args.structured_dir, allowed_docs=allowed)
        print(f"Law source: case corpus ({len(retriever.usage)} clause signatures).")
    print(f"Loading embedding index from {args.embed_dir} ...")
    store = EmbeddingStore(args.embed_dir, args.structured_dir, allowed_docs=allowed).load()
    print(f"Index: {len(store.chunks)} chunks.")
    agent = build_agent(store, retriever, chain=chain,
                        max_additional_law_rounds=args.max_law_rounds,
                        query_fields=args.query_fields,
                        instructions=harness["stage_systems"])

    if args.file:
        files = [args.structured_dir / args.file]
    elif args.split:
        files = [args.structured_dir / f"{d}.json" for d in sorted(load_splits()[args.split])][: args.limit]
    else:
        files = sorted(args.structured_dir.glob("*.json"))[: args.limit]
    if not files:
        ap.error("Provide --file or --limit")
    args.out.mkdir(parents=True, exist_ok=True)

    for fp in files:
        doc_id = fp.stem
        print(f"\n=== {doc_id} ===")
        try:
            state = run_case(agent, doc_id, fp, payload_fields=args.payload_fields)
        except Exception as e:
            print(f"  FAILED: {e}")
            continue
        la = state.get("legal_analysis") or {}
        sel = la.get("selected_offence") or {}
        print(f"  offence: {sel.get('offence_name')} "
              f"({sel.get('Dieu')}-{sel.get('Khoan')}-{sel.get('Diem')})")
        print(f"  similar_cases: {len(state.get('similar_cases') or [])}, "
              f"calibration: {len(state.get('calibration_cases') or [])}")
        for d in ((state.get("final_output") or {}).get("prediction") or {}).get("defendants", []):
            print(f"  {d.get('Bi_Cao')}: {d.get('Toi_Danh')} -> {d.get('Phat_Tu')}")
        result = {
            "doc_id": doc_id,
            "final_output": state.get("final_output"),
            "trace": {
                "analysis": state.get("analysis"),
                "legal_analysis": la,
                "offense_articles": [
                    {"query": r["query"], "found": r["found"], "level": r["level"]}
                    for r in state.get("offense_articles") or []],
                "similar_cases": state.get("similar_cases"),
                "calibration_cases": state.get("calibration_cases"),
            },
            "usage": state.get("usage_log"),
            "errors": state.get("errors"),
        }
        out_path = args.out / f"{doc_id}.json"
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  saved -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
