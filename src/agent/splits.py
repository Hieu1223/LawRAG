"""
splits.py
─────────
Deterministic 80/10/10 split over work_dir/structured_json case names.

  train (80%) : the ONLY cases the agent may retrieve from (vector store)
  val   (10%) : dev set for the self-evolving harness loop (evolve.py)
  test  (10%) : final holdout, scored once by evaluate_final.py

Persisted to work_dir/splits.json so every run shares the same partition.
"""

import json
import random
from pathlib import Path
from typing import Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parents[2]
SPLITS_FILE = BASE_DIR / "work_dir" / "splits.json"
STRUCTURED_DIR = BASE_DIR / "work_dir" / "structured_json"

RATIOS = (0.8, 0.1, 0.1)
SEED = 20261207


def build(structured_dir: Path = STRUCTURED_DIR, seed: int = SEED) -> Dict[str, List[str]]:
    names = sorted(p.stem for p in Path(structured_dir).glob("*.json"))
    rng = random.Random(seed)
    rng.shuffle(names)
    n = len(names)
    n_tr = int(round(n * RATIOS[0]))
    n_va = int(round(n * RATIOS[1]))
    splits = {
        "train": names[:n_tr],
        "val": names[n_tr:n_tr + n_va],
        "test": names[n_tr + n_va:],
    }
    SPLITS_FILE.parent.mkdir(parents=True, exist_ok=True)
    SPLITS_FILE.write_text(json.dumps(
        {"seed": seed, "ratios": RATIOS, "counts": {k: len(v) for k, v in splits.items()},
         "splits": splits}, ensure_ascii=False, indent=2), encoding="utf-8")
    return splits


def load(rebuild: bool = False) -> Dict[str, List[str]]:
    if rebuild or not SPLITS_FILE.exists():
        return build()
    return json.loads(SPLITS_FILE.read_text(encoding="utf-8"))["splits"]


def names_for(split: str, splits: Optional[Dict[str, List[str]]] = None) -> set:
    return set((splits or load())[split])
