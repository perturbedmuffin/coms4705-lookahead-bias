"""M3: LoRA SFT with TRL, on "As of December Y" prompts with the pre-Y answer as target (train split, train years).

Prompts are rendered with the same non-thinking chat template used at evaluation; TRL scores only the completion.
Usage: uv run python scripts/train_lora_sft.py configs/lookahead/m3_lora.yaml [--check] -> results/<run_id>/adapter
"""
from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "defaults"))

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from common import finish_run, start_run
from lm import chat_text
from lookahead import TRAIN_YEARS, dated_prompt


def main() -> None:
    cfg, run_dir = start_run(sys.argv[1])
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    with gzip.open(ROOT / "data" / "lookahead" / "train.jsonl.gz", "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    data = [{"prompt": chat_text(tok, dated_prompt(r["question"], int(y))), "completion": rec["pre_answer"][0]}
            for r in rows for y, rec in r["cutoffs"].items() if int(y) in TRAIN_YEARS and rec["post_new"]]
    ds = Dataset.from_list(data).shuffle(seed=cfg["seed"])
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], dtype=torch.bfloat16, device_map={"": 0})
    args = SFTConfig(output_dir=str(run_dir / "checkpoints"), num_train_epochs=cfg["epochs"], per_device_train_batch_size=cfg["batch_size"],
                     gradient_accumulation_steps=cfg["grad_accum"], learning_rate=cfg["lr"], lr_scheduler_type="cosine", warmup_steps=cfg["warmup_steps"],
                     logging_steps=10, save_strategy="no", bf16=True, max_length=256, completion_only_loss=True, report_to=[],
                     seed=cfg["seed"], gradient_checkpointing=True, dataloader_num_workers=0)
    lora = LoraConfig(r=cfg["lora_r"], lora_alpha=2 * cfg["lora_r"], lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
    trainer = SFTTrainer(model=model, args=args, train_dataset=ds, processing_class=tok, peft_config=lora)
    batch = trainer.data_collator([trainer.train_dataset[0]])  # the exact tensors training sees
    ids, labels = batch["input_ids"][0].tolist(), batch["labels"][0].tolist()
    target = [t for t, lab in zip(ids, labels) if lab != -100]
    check = {"keys": sorted(trainer.train_dataset[0]), "prompt_tail": tok.decode([t for t, lab in zip(ids, labels) if lab == -100][-12:]),
             "target": tok.decode(target)}
    print(json.dumps(check, ensure_ascii=False))
    if not tok.decode(target).endswith("<|im_end|>") or tok.decode(target).count("<|im_end|>") != 1:
        raise ValueError(f"unexpected completion tokens: {check}")
    if "--check" in sys.argv:
        return
    start = time.time()
    trainer.train()
    trainer.model.save_pretrained(run_dir / "adapter")
    with open(run_dir / "metrics.jsonl", "w") as f:
        for rec in trainer.state.log_history:
            f.write(json.dumps(rec) + "\n")
    finish_run(run_dir, seconds=round(time.time() - start, 1), n_examples=len(ds), check=check)


if __name__ == "__main__":
    main()
