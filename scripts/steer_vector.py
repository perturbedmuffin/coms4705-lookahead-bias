"""M1: difference-of-means steering vectors at every layer, from train-split contrastive pairs.

Pair = the same "As of December Y" prompt answered with the pre-Y answer vs a post-Y answer. Residual stream averaged over
the answer tokens. diff[L] = mean(pre) - mean(post); norm[L] = mean residual norm there, used to scale alpha.
Usage: uv run python scripts/steer_vector.py configs/lookahead/m1_vectors.yaml -> results/<run_id>/vectors.pt
"""
from __future__ import annotations

import gzip
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "defaults"))

import torch

from common import finish_run, start_run
from lm import chat_text, load_model
from lookahead import TRAIN_YEARS, dated_prompt


@torch.no_grad()
def answer_states(model, tok, prompt: str, answer: str) -> torch.Tensor:
    p = tok(prompt, add_special_tokens=False).input_ids
    a = tok(answer, add_special_tokens=False).input_ids
    out = model(input_ids=torch.tensor([p + a], device=model.device), output_hidden_states=True, use_cache=False)
    return torch.stack([h[0, len(p):].float().mean(0) for h in out.hidden_states])  # [layers + 1, d]


def main() -> None:
    cfg, run_dir = start_run(sys.argv[1])
    with gzip.open(ROOT / "data" / "lookahead" / "train.jsonl.gz", "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    rng = random.Random(cfg["seed"])
    pairs = [(r["question"], int(y), rec["pre_answer"][0], rec["post_new"][0]) for r in rows for y, rec in r["cutoffs"].items()
             if int(y) in TRAIN_YEARS and rec["post_new"]]
    pairs = rng.sample(pairs, cfg["n_pairs"])
    model, tok = load_model(cfg["model"], dtype=torch.bfloat16)
    pre = post = norm = None
    for q, y, a_pre, a_post in pairs:
        prompt = chat_text(tok, dated_prompt(q, y))
        hp, hq = answer_states(model, tok, prompt, a_pre), answer_states(model, tok, prompt, a_post)
        pre = hp if pre is None else pre + hp
        post = hq if post is None else post + hq
        n = (hp.norm(dim=-1) + hq.norm(dim=-1)) / 2
        norm = n if norm is None else norm + n
    k = len(pairs)
    vectors = {"diff": (pre - post) / k, "norm": norm / k, "n_pairs": k}
    torch.save(vectors, run_dir / "vectors.pt")
    rel = (vectors["diff"].norm(dim=-1) / vectors["norm"]).tolist()
    finish_run(run_dir, diff_over_norm=[round(x, 4) for x in rel])
    print("diff norm / residual norm by layer:", [round(x, 3) for x in rel])


if __name__ == "__main__":
    main()
