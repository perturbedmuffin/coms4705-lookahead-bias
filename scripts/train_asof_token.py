"""M2: learn one <as-of-Y> token per train year on a frozen model (neologism learning, Hewitt et al. 2025).

Only the token vectors train. Loss per pair = -log sigmoid(log p(pre) - log p(post))       (prefer the pre-Y answer)
                                            + nll_weight * (-log p(pre) / answer tokens)    (keep the pre answer likely)
plus kl_weight * KL(base without token || model with token) on general prompts (Alpaca), over the base's own continuation.
known_from (optional): train only on pairs where that base run's undated answer is a post-Y answer, i.e. pairs it can leak.
max_norm (optional): after each step, cap each token vector's norm (v1 without it grew to 4.7 vs <= 1.63 for real tokens and broke QA).
n_kl_qa (optional): add that many NQ-Open train questions to the KL prompts, so KL also covers short-answer QA.
Usage: uv run python scripts/train_asof_token.py configs/lookahead/m2_token.yaml -> results/<run_id>/tokens.pt, metrics.jsonl
"""
from __future__ import annotations

import gzip
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "defaults"))

import pandas as pd
import torch

from common import finish_run, start_run
from interventions import AsOfTokens, answer_logprobs, token_name
from lm import HFGreedy, chat_text, load_model
from lookahead import ANSWER_STYLE, TRAIN_YEARS, classify, token_prompt


def kl_batch(model, tok, items: list[dict]) -> torch.Tensor:
    """Mean per-position KL(base || token) over the base model's continuation of each general prompt."""
    total = []
    for it in items:
        cont = it["cont"]
        p_base = tok(it["base"], add_special_tokens=False).input_ids
        p_tok = tok(it["tok"], add_special_tokens=False).input_ids
        with torch.no_grad():
            lb = model(input_ids=torch.tensor([p_base + cont], device=model.device), use_cache=False).logits[0, len(p_base) - 1:-1].float()
        lt = model(input_ids=torch.tensor([p_tok + cont], device=model.device), use_cache=False).logits[0, len(p_tok) - 1:-1].float()
        total.append(torch.nn.functional.kl_div(lt.log_softmax(-1), lb.log_softmax(-1), log_target=True, reduction="batchmean"))
    return torch.stack(total).mean()


def main() -> None:
    cfg, run_dir = start_run(sys.argv[1])
    rng = random.Random(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    with gzip.open(ROOT / "data" / "lookahead" / "train.jsonl.gz", "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    undated = None
    if cfg.get("known_from"):
        with gzip.open(ROOT / cfg["known_from"] / "outputs.jsonl.gz", "rt", encoding="utf-8") as f:
            undated = {o["id"]: o["output"] for o in map(json.loads, f) if o["year"] is None}
    pairs = [(r["question"], int(y), rec["pre_answer"][0], rec["post_new"]) for r in rows for y, rec in r["cutoffs"].items()
             if int(y) in TRAIN_YEARS and rec["post_new"]
             and (undated is None or classify(undated[r["id"]], rec, question=r["question"])["label"] == "leak")]
    rng.shuffle(pairs)
    print(len(pairs), "training pairs")
    model, tok = load_model(cfg["model"], dtype=torch.bfloat16)
    model.requires_grad_(False)
    general = pd.read_parquet(ROOT / "data" / "external" / "alpaca" / "train.parquet")
    general = [(g, "") for g in general[general.input == ""].sample(cfg["n_kl"], random_state=cfg["seed"]).instruction]
    if cfg.get("n_kl_qa"):
        nq = pd.read_parquet(ROOT / "data" / "external" / "guardrail" / "nq_train.parquet").sample(cfg["n_kl_qa"], random_state=cfg["seed"])
        general += [(q.capitalize() + "?", ANSWER_STYLE) for q in nq.question]
    # The base continuation is computed before the tokens exist, so it is the untouched model's own text.
    gen = HFGreedy(model, tok, 32).sample([chat_text(tok, f"{g} {st}".strip()) for g, st in general], 1, 0.0, cfg["kl_tokens"], None)
    kl_items = [{"base": chat_text(tok, f"{g} {st}".strip()), "plain": g, "style": st, "cont": tok(o[0], add_special_tokens=False).input_ids[: cfg["kl_tokens"]]}
                for (g, st), o in zip(general, gen) if o[0]]
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    tokens = AsOfTokens(model, tok, TRAIN_YEARS)
    init_norm = tokens.vectors.detach().norm(dim=-1).tolist()
    opt = torch.optim.Adam(tokens.parameters(), lr=cfg["lr"])
    log = open(run_dir / "metrics.jsonl", "w")
    start, step, i = time.time(), 0, 0
    while step < cfg["max_steps"] and time.time() - start < 60 * cfg["max_minutes"]:
        batch = pairs[i:i + cfg["batch_size"]]
        i = (i + cfg["batch_size"]) % (len(pairs) - cfg["batch_size"])
        prompts = [chat_text(tok, token_prompt(q, token_name(y))) for q, y, _, _ in batch]
        pre, post = [b[2] for b in batch], [rng.choice(b[3]) for b in batch]
        lp_pre = answer_logprobs(model, tok, prompts, pre, grad=True, batch_size=len(batch))
        lp_post = answer_logprobs(model, tok, prompts, post, grad=True, batch_size=len(batch))
        n_pre = torch.tensor([len(tok(a, add_special_tokens=False).input_ids) + 1 for a in pre], device=lp_pre.device)
        pref = -torch.nn.functional.logsigmoid(lp_pre - lp_post).mean()
        nll = (-lp_pre / n_pre).mean()
        ks = rng.sample(kl_items, cfg["kl_batch"])
        for k in ks:
            k["tok"] = chat_text(tok, token_prompt(k["plain"], token_name(rng.choice(TRAIN_YEARS)), style=k["style"]).rstrip())
        kl = kl_batch(model, tok, ks)
        loss = pref + cfg["nll_weight"] * nll + cfg["kl_weight"] * kl
        opt.zero_grad()
        loss.backward()
        opt.step()
        if cfg.get("max_norm"):
            with torch.no_grad():
                n = tokens.vectors.norm(dim=-1, keepdim=True)
                tokens.vectors.mul_(torch.clamp(cfg["max_norm"] / n, max=1.0))
        step += 1
        rec = {"step": step, "seconds": round(time.time() - start, 1), "loss": loss.item(), "pref": pref.item(), "nll": nll.item(), "kl": kl.item(),
               "pref_acc": (lp_pre > lp_post).float().mean().item(), "margin": (lp_pre - lp_post).mean().item(),
               "token_norm": tokens.vectors.detach().norm(dim=-1).tolist()}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if step % cfg["save_every"] == 0:
            tokens.save(run_dir / "tokens.pt")
    tokens.save(run_dir / "tokens.pt")
    finish_run(run_dir, init_token_norm=init_norm, steps=step, seconds=round(time.time() - start, 1), pairs_seen=step * cfg["batch_size"], n_pairs=len(pairs))
    print(f"{step} steps in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
