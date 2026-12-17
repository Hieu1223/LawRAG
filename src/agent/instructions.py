"""
instructions.py
───────────────
Versioned harness instructions for the self-evolving loop. Following
"Don't Train the Model, Evolve the Harness": the model, graph, tools and
schemas stay frozen; ONLY the stage instruction texts are evolved.

Storage layout (work_dir/harness/):
  instructions/v{n}.json   {version, parent, note, mechanism, stage_systems, objective}
  instructions/best.json   pointer to current best version + its objective
  eval_cache.json          {sha(task_set+version): eval record}
  history.jsonl            one line per loop iteration
"""

import json
import hashlib
from pathlib import Path
from typing import Optional

BASE_DIR = Path(__file__).resolve().parents[2]
HARNESS_DIR = BASE_DIR / "work_dir" / "harness"
INSTR_DIR = HARNESS_DIR / "instructions"

STAGES = ("analysis", "legal_analysis", "final")


def default_stage_systems() -> dict:
    from . import prompts
    return {
        "analysis": prompts.STAGE1_SYSTEM,
        "legal_analysis": prompts.STAGE2_SYSTEM,
        "final": prompts.FINAL_SYSTEM,
    }


def _fingerprint(stage_systems: dict) -> str:
    blob = json.dumps({k: stage_systems.get(k, "") for k in STAGES}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def new_version(stage_systems: dict, note: str, mechanism: str, parent: int,
                objective: Optional[dict] = None) -> dict:
    INSTR_DIR.mkdir(parents=True, exist_ok=True)
    existing = sorted(INSTR_DIR.glob("v*.json"))
    version = len(existing)
    record = {
        "version": version,
        "parent": parent,
        "note": note,
        "mechanism": mechanism,
        "fingerprint": _fingerprint(stage_systems),
        "stage_systems": {k: stage_systems[k] for k in STAGES},
        "objective": objective,
    }
    (INSTR_DIR / f"v{version}.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return record


def load_version(version: int) -> dict:
    return json.loads((INSTR_DIR / f"v{version}.json").read_text(encoding="utf-8"))


def save_best(record: dict, objective: dict) -> None:
    INSTR_DIR.mkdir(parents=True, exist_ok=True)
    (INSTR_DIR / "best.json").write_text(json.dumps(
        {"version": record["version"], "fingerprint": record["fingerprint"],
         "objective": objective}, ensure_ascii=False, indent=2), encoding="utf-8")


def load_best() -> Optional[dict]:
    p = INSTR_DIR / "best.json"
    if not p.exists():
        return None
    ptr = json.loads(p.read_text(encoding="utf-8"))
    return load_version(ptr["version"])


def init_baseline() -> dict:
    """Ensure v0 (the hand-written prompts) exists; return the current best."""
    if not (INSTR_DIR / "v0.json").exists():
        new_version(default_stage_systems(), note="baseline (hand-engineered prompts)",
                    mechanism="none", parent=-1)
    best = load_best()
    return best or load_version(0)


# ── eval cache ───────────────────────────────────────────────────────────

def _cache_path() -> Path:
    HARNESS_DIR.mkdir(parents=True, exist_ok=True)
    return HARNESS_DIR / "eval_cache.json"


def cache_key(fingerprint: str, task_ids: list, trials: int) -> str:
    return hashlib.sha256(
        json.dumps([fingerprint, sorted(task_ids), trials], ensure_ascii=False).encode()
    ).hexdigest()[:24]


def cache_get(key: str) -> Optional[dict]:
    p = _cache_path()
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8")).get(key)


def cache_put(key: str, record: dict) -> None:
    p = _cache_path()
    cache = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    cache[key] = record
    p.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")


def append_history(entry: dict) -> None:
    HARNESS_DIR.mkdir(parents=True, exist_ok=True)
    with open(HARNESS_DIR / "history.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
