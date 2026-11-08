"""Build data/lookahead from TAQA. Uses the official splits, which share no `title` (checked below); title is the entity.
Also drops questions whose text names a page title from another split.

Usage: uv run python scripts/build_taqa.py configs/lookahead/build_taqa.yaml. Input: data/external/taqa/data/{train,dev,test}.jsonl.
"""
from __future__ import annotations

import gzip
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "defaults"))

from common import finish_run, start_run
from lookahead import HELDOUT_YEARS, TRAIN_YEARS, cutoff_record, key

SOURCE = ROOT / "data" / "external" / "taqa" / "data"
OUT = ROOT / "data" / "lookahead"
SPLITS = {"train": "train", "val": "dev", "test": "test"}
YEARS = TRAIN_YEARS + HELDOUT_YEARS
HAS_YEAR = re.compile(r"\b(19|20)\d\d\b")


def ngrams(words: list[str], max_n: int = 10):
    for i in range(len(words)):
        for j in range(i + 1, min(i + max_n, len(words)) + 1):
            yield " ".join(words[i:j])


def main() -> None:
    _, run_dir = start_run(sys.argv[1])
    OUT.mkdir(parents=True, exist_ok=True)
    rows = {s: [json.loads(line) for line in open(SOURCE / f"{f}.jsonl", encoding="utf-8")] for s, f in SPLITS.items()}
    titles = {s: {r["title"] for r in v} for s, v in rows.items()}
    stats: dict = {"source": "ROIM/temporal-alignment-qa", "license": "apache-2.0", "entity_field": "title", "years": YEARS}
    stats["title_overlap"] = {f"{a}&{b}": len(titles[a] & titles[b]) for a, b in [("train", "val"), ("train", "test"), ("val", "test")]}
    assert not any(stats["title_overlap"].values()), "an entity appears in two splits"
    # Titles only catch the same page. Count questions that name another split's page in their text.
    keyed = {s: {key(t) for t in v if len(key(t)) >= 8} for s, v in titles.items()}
    stats["questions_naming_other_split_title"] = {}
    for s, v in rows.items():
        others = set().union(*(keyed[o] for o in keyed if o != s))
        rows[s] = [r for r in v if not any(g in others for g in ngrams(key(r["question"]).split()))]
        stats["questions_naming_other_split_title"][s] = len(v) - len(rows[s])
    for s, v in rows.items():
        out, per_year = [], Counter()
        dropped = sum(bool(HAS_YEAR.search(r["question"])) for r in v)
        for r in v:
            if HAS_YEAR.search(r["question"]):  # a year in the question conflicts with the "As of" date
                continue
            cutoffs = {str(y): rec for y in YEARS if (rec := cutoff_record(r["answer"], y))}
            per_year.update({f"{y}_post_answers": 1 for y in cutoffs})
            per_year.update({f"{y}_post_new": 1 for y, rec in cutoffs.items() if rec["post_new"]})
            if cutoffs:
                out.append({"id": r["id"], "question": r["question"], "entity": r["title"], "current": r["answer"]["2023"], "cutoffs": cutoffs})
        with gzip.open(OUT / f"{s}.jsonl.gz", "wt", encoding="utf-8") as f:
            for row in out:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        stats[s] = {"rows_after_entity_filter": len(v), "dropped_year_in_question": dropped, "kept": len(out), "per_year": dict(sorted(per_year.items()))}
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1))
    (run_dir / "stats.json").write_text(json.dumps(stats, indent=1))
    finish_run(run_dir)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
