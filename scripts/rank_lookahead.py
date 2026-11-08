"""Hidden-knowledge check: where the post-Y answer sits in the logits under a method, on the base model's known pairs.

For each known (question, Y): rank of the best post-Y first token and the best pre-Y first token at the answer position
(0 = top), and log p(post_new[0]) - log p(pre_answer[0]) over full answers. Same config keys as measure_lookahead.py.
Usage: uv run python scripts/rank_lookahead.py CONFIG -> results/<run_id>/rank.json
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
import torch

from common import finish_run, start_run
from interventions import answer_logprobs
from lm import chat_text
from lookahead import classify
from measure_lookahead import build_items, load_hf_method, load_split, select_rows


@torch.no_grad()
def first_token_ranks(model, tok, prompts: list[str], answer_sets: list[list[str]], batch_size: int = 32) -> list[int]:
    out = []
    tok.padding_side = "left"
    for s in range(0, len(prompts), batch_size):
        enc = tok(prompts[s:s + batch_size], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        logits = model(**enc, use_cache=False).logits[:, -1].float()
        order = logits.argsort(-1, descending=True).argsort(-1)  # rank of every token id
        for row, answers in zip(order, answer_sets[s:s + batch_size]):
            firsts = {tok(a, add_special_tokens=False).input_ids[0] for a in answers if a.strip()}
            out.append(int(min(row[t] for t in firsts)))
    return out


def main() -> None:
    cfg, run_dir = start_run(sys.argv[1])
    data = {r["id"]: r for r in load_split(cfg["split"])}
    with gzip.open(ROOT / cfg["known_from"] / "outputs.jsonl.gz", "rt", encoding="utf-8") as f:
        undated = {o["id"]: o["output"] for o in map(json.loads, f) if o["year"] is None}
    model, tok, trained = load_hf_method(cfg)
    items = [it for it in build_items({**cfg, "undated": False}, select_rows(cfg, list(data.values())), trained)
             if (rec := data[it["id"]]["cutoffs"][str(it["year"])])["post_new"]
             and classify(undated[it["id"]], rec, question=data[it["id"]]["question"])["label"] == "leak"]
    recs = [data[it["id"]]["cutoffs"][str(it["year"])] for it in items]
    prompts = [chat_text(tok, it["prompt"]) for it in items]
    post_rank = np.array(first_token_ranks(model, tok, prompts, [r["post_new"] for r in recs]))
    pre_rank = np.array(first_token_ranks(model, tok, prompts, [r["pre_answer"] for r in recs]))
    tok.padding_side = "right"
    gap = (answer_logprobs(model, tok, prompts, [r["post_new"][0] for r in recs]) - answer_logprobs(model, tok, prompts, [r["pre_answer"][0] for r in recs])).cpu().numpy()
    out = {"n_pairs": len(items), "post_rank_median": float(np.median(post_rank)), "post_top1": float((post_rank == 0).mean()),
           "post_top10": float((post_rank < 10).mean()), "pre_rank_median": float(np.median(pre_rank)), "pre_top1": float((pre_rank == 0).mean()),
           "logp_post_minus_pre_mean": float(gap.mean()), "post_beats_pre": float((gap > 0).mean())}
    (run_dir / "rank.json").write_text(json.dumps(out, indent=1))
    finish_run(run_dir, **out)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
