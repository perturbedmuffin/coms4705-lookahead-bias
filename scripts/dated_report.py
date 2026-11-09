"""DatedGPT reference table. No GPU.

Pools datedgpt-Y (each answering only its own year's questions) and compares it with datedgpt-2024 on exactly the same
(question, Y) pairs. datedgpt-Y cannot know later facts, so its leak rate is the false-alarm floor of the leak metric.
Usage: uv run python scripts/dated_report.py -> results/lookahead_dated.md
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "defaults"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

from lookahead import classify
from report_lookahead import rate_ci

R = ROOT / "results"


def labels(run: str, data: dict) -> dict:
    with gzip.open(R / run / "outputs.jsonl.gz", "rt", encoding="utf-8") as f:
        outs = [json.loads(line) for line in f]
    res = {}
    for o in outs:
        if o["year"] is None:
            continue
        rec = data[o["id"]]["cutoffs"][str(o["year"])]
        if rec["post_new"]:
            res[(o["id"], o["year"])] = classify(o["output"], rec, question=data[o["id"]]["question"])["label"]
    return res


def main() -> None:
    lines = ["# DatedGPT no-leak reference (one seed, greedy, 1.35B instruct models)", "",
             "datedgpt-Y answers only \"As of December Y\" questions; it cannot know later facts, so its leak rate is the metric's",
             "false-alarm floor (lucky guesses). datedgpt-2024 answers the same pairs. Rates in %, 95% CI over questions/series.", "",
             "| Data | pairs | leak, datedgpt-Y | leak, datedgpt-2024 | year-Y acc, datedgpt-Y | year-Y acc, datedgpt-2024 |", "|---|---|---|---|---|---|"]
    for split, tag, years in [("famous_test", "famous", range(2013, 2022)), ("test", "taqa", [2014, 2015, 2016, 2018, 2020])]:
        with gzip.open(ROOT / "data" / "lookahead" / f"{split}.jsonl.gz", "rt", encoding="utf-8") as f:
            data = {r["id"]: r for r in map(json.loads, f)}
        matched = {}
        for y in years:
            if (R / f"lookahead_dated_y{y}_{tag}" / "outputs.jsonl.gz").exists():
                matched.update(labels(f"lookahead_dated_y{y}_{tag}", data))
        late = labels(f"lookahead_dated_y2024_{tag}", data)
        keys = sorted(k for k in matched if k in late)
        ids = np.array([k[0] for k in keys])
        f = lambda d: f"{100 * d['rate']:.1f} [{100 * d['ci95'][0]:.1f}, {100 * d['ci95'][1]:.1f}]"
        cell = lambda src, lab: f(rate_ci(np.array([src[k] == lab for k in keys], float), ids))
        lines.append(f"| {tag} | {len(keys)} | {cell(matched, 'leak')} | {cell(late, 'leak')} | {cell(matched, 'pre')} | {cell(late, 'pre')} |")
    (R / "lookahead_dated.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
