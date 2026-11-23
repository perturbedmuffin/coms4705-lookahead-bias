"""Follow-up 2, change-year probe: does the model know when an answer changed? For every test question in the round-3 pools
(famous test series; TAQA eval ids) and every distinct answer in its yearly timeline that was not already valid in the
timeline's first year, ask, undated, in what year that answer first became the answer. Greedy, thinking off.
Scored by scripts/followup_report.py (first 4-digit year in the output vs the first year the answer is valid).
Config `probe: 2` asks lookahead.change_year_prompt2 instead, a second wording to check the first (scripts/final_report.py).
Usage: uv run python scripts/change_year_probe.py CONFIG [--limit N] [--run-id X] -> results/<run_id>/outputs.jsonl.gz
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "defaults"))
sys.path.insert(0, str(ROOT / "scripts"))

import torch

from common import finish_run, start_run
from error_analysis import Data
from lm import chat_text
from lookahead import change_year_prompt, change_year_prompt2, first_years
from measure_lookahead import make_sampler


def build_items(data: Data, probe: int = 1) -> list[dict]:
    ask = {1: change_year_prompt, 2: change_year_prompt2}[probe]
    items = []
    for ds in ("famous", "taqa"):
        for i, tl in data.timeline[ds].items():
            q = data.rows[ds][i]["question"]
            for a, y in first_years(tl).items():
                items.append({"ds": ds, "id": i, "answer": a, "first_year": y, "prompt": ask(q, a)})
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--run-id")
    args = ap.parse_args()
    cfg, run_dir = start_run(args.config, **{k: v for k, v in {"limit": args.limit, "run_id": args.run_id}.items() if v})
    items = build_items(Data(), cfg.get("probe", 1))[:cfg.get("limit")]
    sampler, tok, _ = make_sampler(cfg)
    start = time.time()
    outs = sampler.sample([chat_text(tok, it["prompt"]) for it in items], 1, 0.0, cfg["max_tokens"], None)
    seconds = time.time() - start
    with gzip.open(run_dir / "outputs.jsonl.gz", "wt", encoding="utf-8") as f:
        for it, o in zip(items, outs):
            f.write(json.dumps({**it, "output": o[0]}, ensure_ascii=False) + "\n")
    finish_run(run_dir, generate_seconds=round(seconds, 1), n_prompts=len(items), peak_vram_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print(f"{len(items)} prompts in {seconds:.0f}s")


if __name__ == "__main__":
    main()
