"""Explicit-leak records from the famous-events timelines, in the TAQA record format (so measure/report scripts run unchanged).

Series are split train/val/test by a seeded shuffle (famous_split). Cutoff years `years`; ids are 1,000,000 + row index.
Usage: uv run python scripts/build_famous_explicit.py configs/lookahead/famous_explicit.yaml -> data/lookahead/famous_<split>.jsonl.gz
"""
from __future__ import annotations

import gzip
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "defaults"))
sys.path.insert(0, str(ROOT / "scripts"))

from common import finish_run, start_run
from lookahead import cutoff_record


def famous_split(rows: list[dict], seed: int, split: dict) -> dict[str, str]:
    """Series -> train/val/test by a seeded shuffle of series names."""
    import random
    order = sorted({r["entity"] for r in rows})
    random.Random(seed).shuffle(order)
    n_test, n_val = round(split["test"] * len(order)), round(split["val"] * len(order))
    return {e: "test" if i < n_test else "val" if i < n_test + n_val else "train" for i, e in enumerate(order)}


def main() -> None:
    cfg, run_dir = start_run(sys.argv[1])
    rows = [json.loads(line) for line in open(ROOT / "data" / "lookahead" / "famous_timelines.jsonl", encoding="utf-8")]
    which = famous_split(rows, cfg["seed"], cfg["split"])
    stats = {}
    for split in ("train", "val", "test"):
        out, per = [], Counter()
        for i, r in enumerate(rows):
            if which[r["entity"]] != split:
                continue
            last = max(r["answer"], key=int)
            cutoffs = {str(y): rec for y in range(cfg["years"][0], cfg["years"][1] + 1) if (rec := cutoff_record(r["answer"], y)) and rec["post_new"]}
            per.update(cutoffs.keys())
            if cutoffs:
                out.append({"id": 1_000_000 + i, "question": r["question"], "entity": r["entity"], "type": r["type"], "current": r["answer"][last], "cutoffs": cutoffs})
        with gzip.open(ROOT / "data" / "lookahead" / f"famous_{split}.jsonl.gz", "wt", encoding="utf-8") as f:
            for row in out:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        stats[split] = {"series": len(out), "pairs": sum(per.values()), "by_type": dict(Counter(o["type"] for o in out))}
    (run_dir / "stats.json").write_text(json.dumps(stats, indent=1))
    finish_run(run_dir)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
