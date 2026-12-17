#!/usr/bin/env python
"""
evolve.py
─────────
Self-evolving harness for the ReasonAct agent, implementing the loop from
"Don't Train the Model, Evolve the Harness" (joelniklaus/harness-optimization):

    seed best ─▶ run dev eval ─▶ proposer adds EXACTLY ONE mechanism to the
    instructions ─▶ re-eval candidate on the same dev tasks ─▶ promote only if
    the blended objective clears the noise margin ─▶ repeat (max_iterations)

Frozen parts: base model, LangGraph graph, law retriever, embedding/vector
store, Pydantic schemas. Evolved part: the three stage system prompts.
Split policy (work_dir/splits.json, 80/10/10): retrieval + law corpus see
only the TRAIN split; dev tasks sample from the VAL split; the TEST split is
reserved for evaluate_final.py and never enters this loop.
Leak guard: verdict fields (PHAN_QUYET_CUA_TOA_SO_THAM, De_Nghi_...) are
stripped from the eval payload, and evals are cached by instruction
fingerprint + task set so a stale measurement can't silently promote a
worse harness.

    python src/agent/evolve.py --tasks 4 --iterations 3
    python src/agent/evolve.py --file-ids a.json b.json --trials 2 --margin 0.02
"""

import sys
import json
import argparse
from pathlib import Path
from typing import Annotated, List, Optional, TypedDict

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from langgraph.graph import END, StateGraph  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from src.agent import evaluator, instructions as instr_store  # noqa: E402
from src.agent.graph import DEFAULT_PAYLOAD_FIELDS, build_agent  # noqa: E402
from src.agent.law_corpus import CorpusLawRetriever  # noqa: E402
from src.agent.law_retriever import DEFAULT_LAW_JSON, LawClauseRetriever  # noqa: E402
from src.agent.llm import ask_json  # noqa: E402
from src.agent.run import available_chain  # noqa: E402
from src.agent.splits import load as load_splits  # noqa: E402
from src.agent.vector_store import EMBED_DIR, STRUCTURED_DIR, EmbeddingStore  # noqa: E402

PROPOSER_SYSTEM = """You are the harness optimizer in a Meta-Harness loop (model, tools, graph and output schemas are FROZEN; only agent instruction texts evolve).
Rules:
- Propose exactly ONE mechanism change per iteration: one coherent, named instruction edit (e.g. "night-time conduct checklist", "verdict-clause priority rule", "candidate dedup guidance").
- The new prompt must be a genuine change from the current stage prompt: returning it unchanged, or a variant of a mechanism already listed in previously_tried, will be discarded without evaluation.
- Edit exactly ONE stage's system prompt and return its FULL new text; never return unchanged stages.
- Keep every output-contract requirement intact: the stage must still instruct the model to return ONLY a JSON object matching the embedded schema (keys unchanged).
- NEVER invent, rename or add output keys in the instruction text (e.g. legal_analysis may only use selected_offence, rejected_candidates, supporting_article_assessments, sentencing_bracket, missing_facts, additional_law_queries, confidence). Express new mechanisms through the existing fields.
- Do not reference tools, code, retrieval internals or other stages as the mechanism; instructions only.
- Diagnose from the failure digest: pick the failure class with the largest expected objective gain.
Return a single JSON object, no markdown."""


class HarnessProposal(BaseModel):
    mechanism: str = Field(description="short name of the single mechanism added")
    change_note: str = Field(description="what changed and why, 1-3 sentences")
    target_stage: str = Field(description="analysis | legal_analysis | final")
    new_system_prompt: str = Field(description="FULL replacement text for that stage's system prompt")


class EvolveState(TypedDict, total=False):
    iteration: int
    max_iterations: int
    tasks: List[dict]
    best: Optional[dict]          # instructions version record
    best_eval: Optional[dict]     # {objective, cases, tokens, errors}
    candidate: Optional[dict]
    candidate_eval: Optional[dict]
    promoted: Optional[bool]
    tried_fps: List[str]          # prompt fingerprints already measured
    history: List[dict]
    log: Annotated[List[str], lambda a, b: list(a) + list(b)]


def make_eval_fn(agent_factory, chain, payload_fields, law_tag):
    def evaluate(record: dict, tasks: List[dict], trials: int) -> dict:
        # cache key includes the law source: swapping raw_law.json <-> corpus
        # changes every rollout, so measurements must not be reused across it.
        key = instr_store.cache_key(record["fingerprint"] + "+" + law_tag,
                                    [t["doc_id"] for t in tasks], trials)
        cached = instr_store.cache_get(key)
        if cached:
            return cached
        agent = agent_factory(record["stage_systems"])
        cases, total_tokens, fails = [], 0, []
        for task in tasks:
            for _ in range(trials):
                structured = json.loads(Path(task["path"]).read_text(encoding="utf-8"))
                payload = evaluator.leak_safe_payload(structured, payload_fields)
                if not payload:
                    fails.append(f"{task['doc_id']}: no leak-safe payload fields")
                    continue
                try:
                    state = agent.invoke({
                        "doc_id": task["doc_id"], "case_payload": payload,
                        "law_queries": [], "additional_round": 0,
                        "usage_log": [], "errors": []})
                    out = state.get("final_output")
                    total_tokens += sum(u.get("total_tokens", 0) for u in state.get("usage_log") or [])
                    sc = evaluator.score_case(out, task["truth"])
                    sc.update({"doc_id": task["doc_id"],
                               "expected": [{"Bi_Cao": t["Bi_Cao"],
                                             "clauses": [f"{c.get('Dieu')}-{c.get('Khoan')}-{c.get('Diem')}"
                                                          for c in t["offence_clauses"]],
                                             "crimes": t["crimes"]} for t in task["truth"]],
                               "predicted": {
                                   "defendants": [d.get("Bi_Cao") for d in
                                                  ((out or {}).get("prediction") or {}).get("defendants") or []],
                                   "selected_offence": ((out or {}).get("legal_analysis") or {}).get("selected_offence")},
                               "errors": state.get("errors") or []})
                except Exception as e:
                    sc = {"doc_id": task["doc_id"], "pooled": 0.0, "all_pass": False,
                          "criteria": {}, "errors": [str(e)], "expected": None, "predicted": None}
                    fails.append(f"{task['doc_id']}: {e}")
                cases.append(sc)
        result = {
            "objective": evaluator.objective(cases, total_tokens),
            "cases": cases, "total_tokens": total_tokens, "hard_errors": fails,
        }
        instr_store.cache_put(key, result)
        return result
    return evaluate


def build_failure_digest(eval_record: dict, max_cases: int = 6) -> str:
    lines = []
    for c in (eval_record.get("cases") or [])[:max_cases]:
        crit = c.get("criteria") or {}
        lines.append(json.dumps({
            "doc_id": c.get("doc_id"), "pooled": c.get("pooled"),
            "criteria_pass": {k: v for k, v in crit.items()},
            "expected": c.get("expected"), "predicted": c.get("predicted"),
            "errors": (c.get("errors") or [])[:2]}, ensure_ascii=False)[:1200])
    return "\n".join(lines)


def _tried_summary(limit: int = 12) -> List[dict]:
    """Recent loop history so the proposer can avoid re-pitching dead ends."""
    p = instr_store.HARNESS_DIR / "history.jsonl"
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines()[-limit:]:
        try:
            e = json.loads(line)
        except Exception:
            continue
        out.append({"version": e.get("version"), "mechanism": e.get("mechanism"),
                    "promoted": e.get("promoted"),
                    "objective": (e.get("objective") or {}).get("objective")})
    return out


def build_evolve_graph(store, retriever, chain, tasks, trials, margin,
                       max_iterations, payload_fields, split_tag=""):
    law_tag = (f"{type(retriever).__name__}:"
               f"{len(getattr(retriever, 'usage', {}) or getattr(retriever, 'law', {}))}"
               f"{split_tag}")
    eval_fn = make_eval_fn(
        lambda stage_systems: build_agent(store, retriever, chain=chain,
                                          query_fields=None,
                                          instructions=stage_systems),
        chain, payload_fields, law_tag)

    def init_baseline(state: EvolveState) -> dict:
        best = instr_store.init_baseline()
        ev = eval_fn(best, tasks, trials)
        instr_store.save_best(best, ev["objective"])
        return {"best": best, "best_eval": ev, "iteration": 0,
                "tried_fps": [best["fingerprint"]],
                "log": [f"baseline v{best['version']}: {ev['objective']}"]}

    def propose(state: EvolveState) -> dict:
        best = state["best"]
        user = json.dumps({
            "current_best": {
                "version": best["version"],
                "mechanism": best.get("mechanism"),
                "objective": state["best_eval"]["objective"],
                "stage_systems": best["stage_systems"],
            },
            "stages_allowed": list(instr_store.STAGES),
            "previously_tried": _tried_summary(),
            "failure_digest": build_failure_digest(state["best_eval"]),
            "iteration": state["iteration"],
            "max_iterations": max_iterations,
            "output_schema": {
                "mechanism": "string", "change_note": "string",
                "target_stage": "analysis|legal_analysis|final",
                "new_system_prompt": "string (FULL text of the modified stage)"},
        }, ensure_ascii=False, indent=2)
        obj, usage = ask_json(PROPOSER_SYSTEM, user, HarnessProposal, chain=chain)
        if obj.target_stage not in instr_store.STAGES:
            raise ValueError(f"proposer targeted invalid stage {obj.target_stage!r}")
        systems = dict(best["stage_systems"])
        systems[obj.target_stage] = obj.new_system_prompt
        cand = instr_store.new_version(systems, note=obj.change_note,
                                       mechanism=obj.mechanism, parent=best["version"])
        tried = list(state.get("tried_fps") or [])
        if cand["fingerprint"] in tried:
            return {"candidate": None, "tried_fps": tried,
                    "log": [f"iter {state['iteration']}: DISCARDED v{cand['version']} "
                            f"[{obj.target_stage}] — prompt text identical to an "
                            f"already-evaluated version"]}
        return {"candidate": cand,
                "log": [f"iter {state['iteration']}: proposed v{cand['version']} "
                        f"[{obj.target_stage}] mechanism={obj.mechanism}"]}

    def evaluate_candidate(state: EvolveState) -> dict:
        if not state.get("candidate"):
            return {"candidate_eval": None}
        ev = eval_fn(state["candidate"], tasks, trials)
        return {"candidate_eval": ev,
                "tried_fps": list(state.get("tried_fps") or []) + [state["candidate"]["fingerprint"]],
                "log": [f"candidate v{state['candidate']['version']}: {ev['objective']}"]}

    def accept_or_reject(state: EvolveState) -> dict:
        cand, ev = state.get("candidate"), state.get("candidate_eval")
        if not cand:
            return {"promoted": False, "log": ["skipped (discarded duplicate)"]}
        best_obj = state["best_eval"]["objective"]["objective"]
        cand_obj = ev["objective"]["objective"]
        promoted = cand_obj >= best_obj + margin
        entry = {"iteration": state["iteration"], "version": cand["version"],
                 "parent": state["best"]["version"], "mechanism": cand["mechanism"],
                 "objective": ev["objective"], "promoted": promoted}
        if promoted:
            cand["objective"] = ev["objective"]
            instr_store.save_best(cand, ev["objective"])
            instr_store.append_history(entry)
            return {"best": cand, "best_eval": ev, "promoted": True,
                    "log": [f"PROMOTED v{cand['version']} ({best_obj:.4f} -> {cand_obj:.4f})"]}
        instr_store.append_history(entry)
        return {"promoted": False, "candidate": None, "candidate_eval": None,
                "log": [f"REJECTED v{cand['version']} ({cand_obj:.4f} < "
                        f"{best_obj:.4f} + margin {margin})"]}

    def route(state: EvolveState) -> str:
        return "propose" if state["iteration"] + 1 < max_iterations else "finalize"

    def increment(state: EvolveState) -> dict:
        return {"iteration": state["iteration"] + 1}

    def finalize(state: EvolveState) -> dict:
        best = state["best"]
        out = {"best_version": best["version"], "mechanism": best.get("mechanism"),
               "objective": state["best_eval"]["objective"],
               "per_iteration": state.get("log")}
        instr_store.HARNESS_DIR.mkdir(parents=True, exist_ok=True)
        (instr_store.HARNESS_DIR / "evolution_report.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"log": [f"done: best v{best['version']} "
                        f"{state['best_eval']['objective']['objective']}"]}

    g = StateGraph(EvolveState)
    g.add_node("init_baseline", init_baseline)
    g.add_node("propose", propose)
    g.add_node("evaluate_candidate", evaluate_candidate)
    g.add_node("accept_or_reject", accept_or_reject)
    g.add_node("increment", increment)
    g.add_node("finalize", finalize)
    g.set_entry_point("init_baseline")
    g.add_edge("init_baseline", "propose")
    g.add_edge("propose", "evaluate_candidate")
    g.add_edge("evaluate_candidate", "accept_or_reject")
    g.add_edge("accept_or_reject", "increment")
    g.add_conditional_edges("increment", route,
                            {"propose": "propose", "finalize": "finalize"})
    g.add_edge("finalize", END)
    return g.compile()


def main() -> int:
    ap = argparse.ArgumentParser(description="Self-evolving harness loop for the ReasonAct agent")
    ap.add_argument("--tasks", type=int, default=4, help="dev-set size (labeled cases)")
    ap.add_argument("--file-ids", nargs="+", help="explicit structured_json file names")
    ap.add_argument("--iterations", type=int, default=3)
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--margin", type=float, default=0.02,
                    help="objective improvement required to promote")
    ap.add_argument("--cost-weight", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--payload-fields", nargs="+", default=DEFAULT_PAYLOAD_FIELDS)
    ap.add_argument("--structured-dir", type=Path, default=STRUCTURED_DIR)
    ap.add_argument("--embed-dir", type=Path, default=EMBED_DIR)
    ap.add_argument("--law-json", type=Path, default=DEFAULT_LAW_JSON)
    ap.add_argument("--provider")
    ap.add_argument("--model")
    ap.add_argument("--dev-split", default="val",
                    help="Split to sample dev tasks from (default: val). Use 'all' to ignore splits.")
    ap.add_argument("--no-split-guard", action="store_true",
                    help="Index/retrieve ALL cases and mine law from ALL files (default: train split only)")
    args = ap.parse_args()

    chain = [(args.provider, args.model)] if args.provider else available_chain()
    splits = load_splits()
    allowed = None if args.no_split_guard else set(splits["train"])
    # parser tag: the skeleton/coercion changes of 2026-12-07 invalidate all
    # earlier rollout measurements, independent of instructions or law source
    split_tag = ("" if args.no_split_guard else "|split:train80") + "|parser:2026-12-07b"
    if args.file_ids:
        tasks = []
        for name in args.file_ids:
            fp = args.structured_dir / name
            truth = evaluator.ground_truth(json.loads(fp.read_text(encoding="utf-8")))
            if truth:
                tasks.append({"doc_id": fp.stem, "path": fp, "truth": truth})
        leaked = [t["doc_id"] for t in tasks if t["doc_id"] in set(splits["test"])]
        if leaked and not args.no_split_guard:
            print(f"WARNING: --file-ids touch the FINAL TEST split: {leaked}")
    else:
        pool = None if args.dev_split == "all" or args.no_split_guard else set(splits[args.dev_split])
        tasks = evaluator.sample_tasks(args.structured_dir, args.tasks,
                                       seed=args.seed, split_names=pool)
    if not tasks:
        print("No labeled dev tasks found."); return 1
    print(f"Dev set ({len(tasks)}, split={args.dev_split}): {[t['doc_id'] for t in tasks]}")

    print("Loading embedding index...")
    store = EmbeddingStore(args.embed_dir, args.structured_dir, allowed_docs=allowed).load()
    print(f"Index: {len(store.chunks)} chunks")
    if args.law_json.exists():
        retriever = LawClauseRetriever(args.law_json)
        print(f"Law source: {args.law_json}")
    else:
        retriever = CorpusLawRetriever(args.structured_dir, allowed_docs=allowed)
        print(f"Law source: case corpus ({len(retriever.usage)} clause signatures)")

    graph = build_evolve_graph(store, retriever, chain, tasks, args.trials,
                               args.margin, args.iterations, args.payload_fields,
                               split_tag=split_tag)
    final = graph.invoke({"iteration": 0, "max_iterations": args.iterations,
                          "tasks": tasks, "history": [], "log": []})
    for line in final.get("log", []):
        print(" •", line)
    print(f"\nReport: {instr_store.HARNESS_DIR / 'evolution_report.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
