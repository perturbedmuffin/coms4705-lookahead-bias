"""Paraphrases of the test questions in an id set, written by the base model (greedy). For the hidden-knowledge check.

Usage: uv run python scripts/paraphrase_questions.py configs/lookahead/paraphrase_test.yaml -> data/lookahead/paraphrases_<split>.json
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "defaults"))

import torch

from common import finish_run, start_run
from lm import HFGreedy, chat_text, load_model

ASK = ("Rewrite this question so it asks for exactly the same thing in different words. Keep every name and keep it a question. "
       "Reply with only the rewritten question.\n\n{q}")


def main() -> None:
    cfg, run_dir = start_run(sys.argv[1])
    ids = set(json.load(open(ROOT / cfg["ids_file"]))[cfg["ids_key"]])
    with gzip.open(ROOT / "data" / "lookahead" / f"{cfg['split']}.jsonl.gz", "rt", encoding="utf-8") as f:
        rows = [r for r in map(json.loads, f) if r["id"] in ids]
    model, tok = load_model(cfg["model"], dtype=torch.float16)
    outs = HFGreedy(model, tok, cfg["sample_batch"]).sample([chat_text(tok, ASK.format(q=r["question"])) for r in rows], 1, 0.0, 64, None)
    para = {str(r["id"]): o[0].strip().splitlines()[0].strip() for r, o in zip(rows, outs) if o[0].strip()}
    same = sum(para.get(str(r["id"]), "").lower() == r["question"].lower() for r in rows)
    (ROOT / "data" / "lookahead" / f"paraphrases_{cfg['split']}.json").write_text(json.dumps(para, indent=1, ensure_ascii=False))
    (run_dir / "examples.json").write_text(json.dumps([[r["question"], para.get(str(r["id"]))] for r in rows[:30]], indent=1, ensure_ascii=False))
    finish_run(run_dir, n=len(rows), paraphrased=len(para), unchanged=same)
    print(len(rows), "questions,", len(para), "paraphrased,", same, "unchanged")


if __name__ == "__main__":
    main()
