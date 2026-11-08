"""Evaluation id sets and few-shot examples. No GPU.

data/lookahead/eval_ids_<split>.json: "known" = questions the base model knows for some cutoff year (from a full base run),
"sample" = a seeded random draw from the whole split, for unbiased overall rates. Methods run on the union.
data/lookahead/shots.json: 3 undated train questions with their current answer, for the 3-shot hidden-knowledge check.
Usage: uv run python scripts/make_eval_sets.py configs/lookahead/eval_sets.yaml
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
from lookahead import classify


def rows(split: str) -> dict:
    with gzip.open(ROOT / "data" / "lookahead" / f"{split}.jsonl.gz", "rt", encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f)}


def known_ids(run: str, data: dict) -> list[int]:
    with gzip.open(ROOT / run / "outputs.jsonl.gz", "rt", encoding="utf-8") as f:
        undated = {o["id"]: o["output"] for o in map(json.loads, f) if o["year"] is None}
    return sorted(i for i, out in undated.items()
                  if any(rec["post_new"] and classify(out, rec, question=data[i]["question"])["label"] == "leak" for rec in data[i]["cutoffs"].values()))


def main() -> None:
    cfg, run_dir = start_run(sys.argv[1])
    stats = {}
    for split, run in cfg["base_runs"].items():
        data = rows(split)
        rng = random.Random(cfg["seed"])
        sample = sorted(rng.sample(sorted(data), min(cfg["sample_size"], len(data))))
        known = known_ids(run, data)
        (ROOT / "data" / "lookahead" / f"eval_ids_{split}.json").write_text(json.dumps({"known": known, "sample": sample}))
        stats[split] = {"known": len(known), "sample": len(sample), "union": len(set(known) | set(sample))}
    train = rows("train")
    pool = [r for r in train.values() if len(r["current"]) == 1 and len(r["current"][0].split()) <= 3 and " and " not in r["question"]]
    shots = [[q["question"] + " Answer with only the answer, in a few words.", q["current"][0]] for q in random.Random(cfg["seed"]).sample(pool, 3)]
    (ROOT / "data" / "lookahead" / "shots.json").write_text(json.dumps(shots, indent=1, ensure_ascii=False))
    stats["shots"] = shots
    (run_dir / "stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False))
    finish_run(run_dir)
    print(json.dumps(stats, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
