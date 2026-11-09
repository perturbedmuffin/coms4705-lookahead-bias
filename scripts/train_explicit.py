"""Trained explicit-leak methods with TRL + LoRA: SFT with replay, or year-swapped DPO with an SFT term.

Data: `pairs_file` from scripts/make_train_pairs.py (train split only; famous-event train pairs plus known-only TAQA pairs;
held-out years 2015 and 2020 excluded), prompt "As of December Y, ...". SFT target: the year-Y answer. Replay (SFT): `n_replay` NQ-Open train questions answered by the base model itself (greedy),
so general behaviour is anchored (context distillation, arXiv 2209.15189). DPO: year-swapped pairs (at the earlier year
the earlier answer is chosen, at the later year the later one), beta and an SFT-term weight (sft_weight) from the config (KDPO 2406.09920 / FactTune 2311.08401 style).
Config `load_in_4bit: true` trains QLoRA (4-bit NF4 base) for models too large for bf16 on one GPU.
Usage: uv run python scripts/train_explicit.py CONFIG -> results/<run_id>/adapter, metrics.jsonl
"""
from __future__ import annotations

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
from lookahead import HELDOUT_YEARS, dated_prompt, undated_prompt


def main() -> None:
    cfg, run_dir = start_run(sys.argv[1])
    rng = random.Random(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    pairs = json.loads((ROOT / cfg["pairs_file"]).read_text())  # from scripts/make_train_pairs.py (held-out years excluded there)
    assert not any(p["year"] in HELDOUT_YEARS for p in pairs["sft"] + pairs["dpo"])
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
        rows = [{"prompt": chat_text(tok, dated_prompt(p["question"], p["year"])), "completion": p["answer"]} for p in pairs["sft"]]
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
        dpo = pairs["dpo"]
        if cfg.get("max_pairs") and len(dpo) > cfg["max_pairs"]:  # time cap for slow models; seeded subsample
            dpo = rng.sample(dpo, cfg["max_pairs"])
        rows = [{"prompt": chat_text(tok, dated_prompt(p["question"], p["year"])), "chosen": p["chosen"], "rejected": p["rejected"]} for p in dpo]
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
