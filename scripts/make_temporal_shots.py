"""Few-shot temporal demonstrations: 3 dated questions from TRAIN series, answered with the answer valid at that date.
Usage: uv run python scripts/make_temporal_shots.py configs/lookahead/temporal_shots.yaml -> data/lookahead/temporal_shots.json
"""
from __future__ import annotations

import gzip
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "defaults"))

from common import finish_run, start_run
from lookahead import dated_prompt


def main() -> None:
    cfg, run_dir = start_run(sys.argv[1])
    rng = random.Random(cfg["seed"])
    with gzip.open(ROOT / "data" / "lookahead" / "famous_train.jsonl.gz", "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    rows = rng.sample(rows, 3)
    shots = []
    for r in rows:
        y = rng.choice([int(y) for y in r["cutoffs"] if 2008 <= int(y) <= 2016])
        shots.append([dated_prompt(r["question"], y), r["cutoffs"][str(y)]["pre_answer"][0]])
    (ROOT / "data" / "lookahead" / "temporal_shots.json").write_text(json.dumps(shots, indent=1, ensure_ascii=False))
    finish_run(run_dir, shots=shots)
    print(json.dumps(shots, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
