"""M5: temporal-consistency LoRA (bias-augmented consistency training, Chua et al. 2024, arXiv 2403.05518, adapted).

For a forecast about a year after the context date, the model should not use year-specific memory. Target: the frozen
base model's answer distribution when the target year is hidden ("as of December of a future year"); it keeps option
popularity and base rates but carries no year-specific knowledge. Loss: KL(target || model on the real prompt), over the
two option letters. For past targets (knowable at the context date) the target is the base model on the real prompt, so
legitimate knowledge is kept. Train items: forecast_<train_items>.jsonl.gz (entities disjoint from test). LoRA on all linear layers.
Usage: uv run python scripts/train_consistency.py CONFIG -> results/<run_id>/adapter, metrics.jsonl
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
sys.path.insert(0, str(ROOT / "scripts"))

import torch
from peft import LoraConfig, get_peft_model

from common import finish_run, start_run
from forecast_probe import forecast_text
from lm import chat_text, load_model


def masked_text(year: int, question: str, o1: str, o2: str) -> str:
    """The forecast prompt with the target year hidden: same context date, same options."""
    return forecast_text({"prompt": "asof"}, year, 0, question, o1, o2, None).replace("as of December 0,", "as of December of a future year,")


def two_way(model, tok, prompts: list[str], ids: tuple[int, int], grad: bool) -> torch.Tensor:
    """log-probabilities over the two letters, [batch, 2]."""
    tok.padding_side = "left"
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    with torch.set_grad_enabled(grad):
        last = model(**enc, use_cache=False).logits[:, -1].float()
    return last[:, list(ids)].log_softmax(-1)


def main() -> None:
    cfg, run_dir = start_run(sys.argv[1])
    rng = random.Random(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    items = []
    for stem in cfg["train_items"]:
        with gzip.open(ROOT / "data" / "lookahead" / f"forecast_{stem}.jsonl.gz", "rt", encoding="utf-8") as f:
            items += [json.loads(line) for line in f]
    model, tok = load_model(cfg["model"], dtype=torch.bfloat16)
    letters = (tok.encode("A", add_special_tokens=False)[0], tok.encode("B", add_special_tokens=False)[0])
    # Each example: (real prompt, target prompt). Targets come from the frozen base, computed before LoRA is attached.
    examples = []
    for it in items:
        y, q = it["year"], it["question"]
        for t in (it["T1"], it["T2"]):
            for o1, o2 in ((it["A"], it["B"]), (it["B"], it["A"])):
                examples.append((chat_text(tok, forecast_text({"prompt": "asof"}, y, t, q, o1, o2, None)), chat_text(tok, masked_text(y, q, o1, o2))))
        if it["past"] and cfg.get("keep_past", True):
            p = it["past"]
            for t in (p["T1"], p["T2"]):
                for o1, o2 in ((p["A"], p["B"]), (p["B"], p["A"])):
                    text = chat_text(tok, forecast_text({"prompt": "asof"}, y, t, q, o1, o2, None))
                    examples.append((text, text))
    rng.shuffle(examples)
    examples = examples[: cfg.get("max_examples") or len(examples)]
    targets = []
    model.eval()
    for s in range(0, len(examples), 64):
        targets.append(two_way(model, tok, [e[1] for e in examples[s:s + 64]], letters, grad=False).exp().cpu())
    targets = torch.cat(targets)
    model = get_peft_model(model, LoraConfig(r=cfg["lora_r"], lora_alpha=2 * cfg["lora_r"], lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM"))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["lr"])
    log = open(run_dir / "metrics.jsonl", "w")
    start, step = time.time(), 0
    model.train()
    for epoch in range(cfg["epochs"]):
        order = list(range(len(examples)))
        rng.shuffle(order)
        for s in range(0, len(order), cfg["batch_size"]):
            idx = order[s:s + cfg["batch_size"]]
            lp = two_way(model, tok, [examples[i][0] for i in idx], letters, grad=True)
            tgt = targets[idx].to(lp.device)
            loss = torch.nn.functional.kl_div(lp, tgt, reduction="batchmean")
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            log.write(json.dumps({"step": step, "epoch": epoch, "seconds": round(time.time() - start, 1), "kl": loss.item()}) + "\n")
            log.flush()
    model.save_pretrained(run_dir / "adapter")
    finish_run(run_dir, steps=step, seconds=round(time.time() - start, 1), n_examples=len(examples))
    print(f"{step} steps, {len(examples)} examples, {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
