"""RLVR pilot: TEMPO-inspired GRPO (mode-separated reward) with TRL GRPOTrainer + LoRA, on the known-only training pairs.

Prompts: the SFT pairs from `pairs_file` (famous TRAIN pairs + TAQA train pairs the base model already knows; no 2015/2020),
"As of December Y, ..." exactly as SFT/DPO. Each prompt carries its gold cutoff record (pre_answer, post_new) from the
train splits. Reward per sampled answer, scored with lookahead.classify against that record (TEMPO, arXiv 2605.18843):
  - leak mode, if any of the group's G answers leaks: -1 for each leaking answer, 0 for the rest;
  - accuracy mode, if none leaks: +1 for the year-Y answer ("pre"), 0 for the rest.
"both" (names the year-Y and a later answer equally well) states a later fact, so it counts as leaking here.
"other" and "abstain" (no gold matched) are unverified: 0 in both modes; abstain is logged to catch winning by refusing.
Config `reward` (default tempo) picks lookahead.group_rewards: tempo (above), or one of the final-report variants without mode
separation, mixed (leak -1, correct +1, else 0) and graded (leak -1 < wrong -1/3 < abstain +1/3 < correct +1).
Usage: uv run python scripts/train_grpo.py CONFIG -> results/<run_id>/adapter, metrics.jsonl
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

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from common import finish_run, start_run
from lm import chat_text
from lookahead import HELDOUT_YEARS, LEAKY, classify, dated_prompt, group_rewards


def gold_records(pairs: list[dict]) -> list[dict]:
    """The cutoff record of each pair, from the train splits; (source, question, year, year-Y answer) must be unique."""
    index = {}
    for split, src in (("famous_train", "famous"), ("train", "taqa")):
        with gzip.open(ROOT / "data" / "lookahead" / f"{split}.jsonl.gz", "rt", encoding="utf-8") as f:
            for r in map(json.loads, f):
                for y, rec in r["cutoffs"].items():
                    index.setdefault((src, r["question"], int(y), rec["pre_answer"][0]), []).append(rec)
    out = []
    for p in pairs:
        recs = {json.dumps(r, sort_keys=True) for r in index[(p["source"], p["question"], p["year"], p["answer"])]}
        assert len(recs) == 1, p
        out.append(json.loads(recs.pop()))
    return out


def make_reward(questions: list[str], records: list[dict], group: int, kind: str = "tempo"):
    def tempo_reward(prompts, completions, pair_idx, log_metric=None, **_) -> list[float]:
        labels = [classify(c, records[i], question=questions[i])["label"] for c, i in zip(completions, pair_idx)]
        assert len(labels) % group == 0
        rewards, leak_groups = [], 0
        for s in range(0, len(labels), group):  # TRL's RepeatSampler puts a prompt's G samples next to each other
            idx, lab = pair_idx[s:s + group], labels[s:s + group]
            assert len(set(idx)) == 1, idx
            leak_groups += any(l in LEAKY for l in lab)
            rewards += group_rewards(lab, kind)
        if log_metric:
            n = len(labels)
            for name in ("leak", "both", "pre", "abstain", "other"):
                log_metric(f"tempo/{name}_rate", sum(l == name for l in labels) / n)
            log_metric("tempo/leak_mode_groups", leak_groups / (n // group))
        return rewards
    return tempo_reward


def main() -> None:
    cfg, run_dir = start_run(sys.argv[1])
    rng = random.Random(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    pairs = json.loads((ROOT / cfg["pairs_file"]).read_text())["sft"]  # known-only year-Y pairs (same data as SFT)
    assert not any(p["year"] in HELDOUT_YEARS for p in pairs)
    if cfg.get("max_prompts") and len(pairs) > cfg["max_prompts"]:  # time cap / smoke test; seeded subsample
        pairs = rng.sample(pairs, cfg["max_prompts"])
    records = gold_records(pairs)
    questions = [p["question"] for p in pairs]
    rows = [{"prompt": chat_text(tok, dated_prompt(p["question"], p["year"])), "pair_idx": i} for i, p in enumerate(pairs)]
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], dtype=torch.bfloat16, device_map={"": 0})
    lora = LoraConfig(r=cfg["lora_r"], lora_alpha=2 * cfg["lora_r"], lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
    G = cfg["num_generations"]
    args = GRPOConfig(output_dir=str(run_dir / "checkpoints"), num_train_epochs=cfg["epochs"], max_steps=cfg.get("max_steps", -1),
                      per_device_train_batch_size=cfg["batch_size"], gradient_accumulation_steps=cfg["grad_accum"],
                      learning_rate=cfg["lr"], lr_scheduler_type="cosine", warmup_steps=cfg.get("warmup_steps", 10),
                      num_generations=G, temperature=cfg["temperature"], max_completion_length=cfg["max_completion_length"],
                      beta=cfg["beta"], logging_steps=cfg.get("logging_steps", 5), save_strategy="no", bf16=True, report_to=[],
                      seed=cfg["seed"], gradient_checkpointing=True, dataloader_num_workers=0)
    trainer = GRPOTrainer(model=model, reward_funcs=make_reward(questions, records, G, cfg.get("reward", "tempo")), args=args,
                          train_dataset=Dataset.from_list(rows), processing_class=tok, peft_config=lora)
    start = time.time()
    trainer.train()
    trainer.model.save_pretrained(run_dir / "adapter")
    with open(run_dir / "metrics.jsonl", "w") as f:
        for rec in trainer.state.log_history:
            f.write(json.dumps(rec) + "\n")
    finish_run(run_dir, seconds=round(time.time() - start, 1), n_examples=len(rows), steps=trainer.state.global_step,
               peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1))
    print(f"trained on {len(rows)} prompts x {G} samples, {trainer.state.global_step} steps in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
