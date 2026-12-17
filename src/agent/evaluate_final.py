#!/usr/bin/env python
"""
evaluate_final.py
─────────────────
Held-out TEST split evaluation (the 10% never used for retrieval, law-corpus
mining, dev eval, or the proposer's failure digest).

    python src/agent/evaluate_final.py --limit 10
    python src/agent/evaluate_final.py --harness v1 --limit 0   # all test cases

Output: work_dir/harness/test_report.json (per-case criteria + aggregate).
Retrieval and the corpus law source stay restricted to the TRAIN split.
"""

import sys
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.agent import evaluator, instructions as instr_store  # noqa: E402
from src.agent.graph import DEFAULT_PAYLOAD_FIELDS, build_agent, run_case  # noqa: E402
from src.agent.law_corpus import CorpusLawRetriever  # noqa: E402
from src.agent.law_retriever import DEFAULT_LAW_JSON, LawClauseRetriever  # noqa: E402
from src.agent.run import available_chain  # noqa: E402
from src.agent.splits import SEED as SPLIT_SEED  # noqa: E402
from src.agent.splits import load as load_splits  # noqa: E402
from src.agent.vector_store import EMBED_DIR, STRUCTURED_DIR, EmbeddingStore  # noqa: E402

BASE_DIR = Path(__file__).resolve().parents[2]


def main() -> int:
    ap = argparse.ArgumentParser(description="Final held-out test evaluation")
    ap.add_argument("--limit", type=int, default=10, help="0 = all test cases")
    ap.add_argument("--harness", default="best", help="best | baseline | vN")
    ap.add_argument("--cost-weight", type=float, default=0.0)
    ap.add_argument("--payload-fields", nargs="+", default=DEFAULT_PAYLOAD_FIELDS)
    ap.add_argument("--structured-dir", type=Path, default=STRUCTURED_DIR)
    ap.add_argument("--embed-dir", type=Path, default=EMBED_DIR)
    ap.add_argument("--law-json", type=Path, default=DEFAULT_LAW_JSON)
    ap.add_argument("--out", type=Path,
                    default=BASE_DIR / "work_dir" / "harness" / "test_report.json")
    args = ap.parse_args()

    splits = load_splits()
    train = set(splits["train"])
    test_names = sorted(splits["test"])
    files = [args.structured_dir / f"{d}.json" for d in test_names]
    if args.limit:
        files = files[: args.limit]

    if args.harness == "baseline":
        instr_store.init_baseline()          # ensures v0.json exists
        harness = instr_store.load_version(0)  # true hand-written baseline, not best
    elif args.harness == "best":
        harness = instr_store.load_best() or instr_store.init_baseline()
    else:
        harness = instr_store.load_version(int(args.harness.lstrip("vV")))
    chain = available_chain()
    print(f"Harness: v{harness['version']} ({harness.get('mechanism')}) | chain: {chain}")

    if args.law_json.exists():
        retriever = LawClauseRetriever(args.law_json)
    else:
        print("Building corpus law index from TRAIN split only ...")
        retriever = CorpusLawRetriever(args.structured_dir, allowed_docs=train)
    store = EmbeddingStore(args.embed_dir, args.structured_dir, allowed_docs=train).load()
    print(f"Law: {len(getattr(retriever, 'usage', {}) or getattr(retriever, 'law', {}))} signatures | "
          f"Index: {len(store.chunks)} chunks (train-only)")

    agent = build_agent(store, retriever, chain=chain,
                        instructions=harness["stage_systems"])

    cases, total_tokens, skipped, rows = [], 0, 0, []
    for fp in files:
        doc_id = fp.stem
        truth = evaluator.ground_truth(json.loads(fp.read_text(encoding="utf-8")))
        if not truth:
            skipped += 1
            print(f"  {doc_id}: no offence ground truth (skip)")
            continue
        try:
            state = run_case(agent, doc_id, fp, payload_fields=args.payload_fields)
        except Exception as e:
            cases.append({"doc_id": doc_id, "pooled": 0.0, "all_pass": False,
                          "criteria": {}, "errors": [str(e)]})
            print(f"  {doc_id}: FAILED {e}")
            continue
        total_tokens += sum(u.get("total_tokens", 0) for u in state.get("usage_log") or [])
        out = state.get("final_output")
        sc = evaluator.score_case(out, truth)
        sc["doc_id"] = doc_id
        cases.append(sc)
        sel = ((out or {}).get("legal_analysis") or {}).get("selected_offence") or {}
        print(f"  {doc_id}: offence {sel.get('Dieu')}-{sel.get('Khoan')}-{sel.get('Diem')} "
              f"pooled={sc['pooled']:.2f} all_pass={sc['all_pass']}")
        rows.append(sc)

    agg = evaluator.objective(cases, total_tokens, cost_weight=args.cost_weight)
    report = {
        "harness_version": harness["version"],
        "mechanism": harness.get("mechanism"),
        "split": {"seed": SPLIT_SEED, "counts": {k: len(v) for k, v in splits.items()}},
        "test_cases_evaluated": len(cases),
        "test_cases_skipped_no_truth": skipped,
        "total_tokens": total_tokens,
        "aggregate": agg,
        "cases": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nAggregate: {agg}")
    print(f"Report -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
