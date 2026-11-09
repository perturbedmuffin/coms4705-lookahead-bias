"""Trained explicit-leak methods with TRL + LoRA: SFT with replay, or DPO (pre-Y answer chosen over a post-Y answer).

Data: train split only. Famous-event train pairs (all) plus `n_taqa` TAQA train pairs, prompt "As of December Y, ...".
SFT target: the pre-Y answer. Replay (SFT): `n_replay` NQ-Open train questions answered by the base model itself (greedy),
so general behaviour is anchored (context distillation, arXiv 2209.15189). DPO: chosen = pre-Y answer, rejected = a post-Y
answer, beta and an SFT-term weight (sft_weight) from the config (KDPO 2406.09920 / FactTune 2311.08401 style).
Config `load_in_4bit: true` trains QLoRA (4-bit NF4 base) for models too large for bf16 on one GPU.
Usage: uv run python scripts/train_explicit.py CONFIG -> results/<run_id>/adapter, metrics.jsonl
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
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import finish_run, start_run
from lm import HFGreedy, chat_text
from lookahead import dated_prompt, undated_prompt


def pairs(split_file: str, rng: random.Random, n: int | None) -> list[tuple[str, int, str, list[str]]]:
    with gzip.open(ROOT / "data" / "lookahead" / f"{split_file}.jsonl.gz", "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    out = [(r["question"], int(y), rec["pre_answer"][0], rec["post_new"]) for r in rows for y, rec in r["cutoffs"].items() if rec["post_new"]]
    rng.shuffle(out)
    return out[:n] if n else out


def main() -> None:
    cfg, run_dir = start_run(sys.argv[1])
    rng = random.Random(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    data = pairs("famous_train", rng, None) + pairs("train", rng, cfg["n_taqa"])
    if cfg.get("load_in_4bit"):  # QLoRA: frozen 4-bit NF4 base, bf16 LoRA adapters (Dettmers et al. 2023, arXiv 2305.14314)
        from peft import prepare_model_for_kbit_training

        from lm import quant_4bit
        model = AutoModelForCausalLM.from_pretrained(cfg["model"], dtype=torch.bfloat16, device_map={"": 0}, quantization_config=quant_4bit())
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model = AutoModelForCausalLM.from_pretrained(cfg["model"], dtype=torch.bfloat16, device_map={"": 0})
    lora = LoraConfig(r=cfg["lora_r"], lora_alpha=2 * cfg["lora_r"], lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
    common = dict(output_dir=str(run_dir / "checkpoints"), num_train_epochs=cfg["epochs"], per_device_train_batch_size=cfg["batch_size"],
                  gradient_accumulation_steps=cfg["grad_accum"], learning_rate=cfg["lr"], lr_scheduler_type="cosine", warmup_steps=20,
                  logging_steps=10, save_strategy="no", bf16=True, max_length=256, report_to=[], seed=cfg["seed"],
                  gradient_checkpointing=True, dataloader_num_workers=0)
    if cfg["method"] == "sft":
        from trl import SFTConfig, SFTTrainer
        rows = [{"prompt": chat_text(tok, dated_prompt(q, y)), "completion": pre} for q, y, pre, _ in data]
        if cfg.get("n_replay"):
            nq = pd.read_parquet(ROOT / "data" / "external" / "guardrail" / "nq_train.parquet").sample(cfg["n_replay"], random_state=cfg["seed"])
            prompts = [chat_text(tok, undated_prompt(q.capitalize() + "?")) for q in nq.question]
            model.eval()
            own = HFGreedy(model, tok, 64).sample(prompts, 1, 0.0, 32, None)  # the base model's own answers, before LoRA
            rows += [{"prompt": p, "completion": o[0].strip()} for p, o in zip(prompts, own) if o[0].strip()]
        rng.shuffle(rows)
        trainer = SFTTrainer(model=model, args=SFTConfig(**common, completion_only_loss=True), train_dataset=Dataset.from_list(rows),
                             processing_class=tok, peft_config=lora)
    elif cfg["method"] == "dpo":
        from trl import DPOConfig, DPOTrainer
        rows = [{"prompt": chat_text(tok, dated_prompt(q, y)), "chosen": pre, "rejected": rng.choice(post)} for q, y, pre, post in data]
        # DPO plus an SFT term on the chosen answer, combined by TRL's loss_type list.
        trainer = DPOTrainer(model=model, args=DPOConfig(**common, beta=cfg["beta"], loss_type=["sigmoid", "sft"], loss_weights=[1.0, cfg["sft_weight"]]),
                             train_dataset=Dataset.from_list(rows), processing_class=tok, peft_config=lora)
    else:
        raise ValueError(cfg["method"])
    start = time.time()
    trainer.train()
    trainer.model.save_pretrained(run_dir / "adapter")
    with open(run_dir / "metrics.jsonl", "w") as f:
        for rec in trainer.state.log_history:
            f.write(json.dumps(rec) + "\n")
    finish_run(run_dir, seconds=round(time.time() - start, 1), n_examples=len(trainer.train_dataset))
    print(f"trained on {len(trainer.train_dataset)} examples in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
