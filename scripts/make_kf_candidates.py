"""Candidate TAQA train questions for a large model's known-only filter: the questions whose year-Y answer a smaller model
(Qwen3-8B) already states under any of its known-filter prompts. Saves hours of 27B generation; it can miss pairs that only
the larger model knows. Usage: uv run python scripts/make_kf_candidates.py SOURCE_TAG TARGET_TAG
-> data/lookahead/kf_candidates_<target>.json ({"known": [question ids]})
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "defaults"))

from lookahead import classify


def main() -> None:
    src, tgt = sys.argv[1], sys.argv[2]
    with gzip.open(ROOT / "data" / "lookahead" / "train.jsonl.gz", "rt", encoding="utf-8") as f:
        data = {r["id"]: r for r in map(json.loads, f)}
    ids = set()
    for style in ("asof", "strict", "persona"):
        with gzip.open(ROOT / "results" / f"lookahead_kf_{src}_{style}" / "outputs.jsonl.gz", "rt", encoding="utf-8") as f:
            for o in map(json.loads, f):
                rec = data[o["id"]]["cutoffs"][str(o["year"])]
                if classify(o["output"], rec, question=data[o["id"]]["question"])["label"] == "pre":
                    ids.add(o["id"])
    (ROOT / "data" / "lookahead" / f"kf_candidates_{tgt}.json").write_text(json.dumps({"known": sorted(ids)}))
    print(f"{len(ids)} candidate questions from {src}")


if __name__ == "__main__":
    main()
