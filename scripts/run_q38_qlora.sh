#!/bin/bash
# QLoRA on Qwen3.8-27B (4-bit NF4 base, HF): base model, SFT + replay and DPO, each on famous events and guardrails.
# TAQA evaluation is skipped here because HF generation on a 27B model is slow. Same step/skip rule as the other queues.
cd "$(dirname "$0")/.."
step() { n=$1; shift; [ -f results/logs/$n.ok ] && return 0; echo "START $n $(date +%T)"; if "$@" > results/logs/$n.log 2>&1; then touch results/logs/$n.ok; echo "DONE $n $(date +%T)"; else echo "FAILED $n $(date +%T)"; fi; }
py() { uv run --no-sync python "$@"; }
C=configs/lookahead/r3
py scripts/make_round3_configs.py q38hf > /dev/null
step r3_q38hf_base_famous py scripts/measure_lookahead.py $C/r3_q38hf_base_famous.yaml
step r3_q38hf_plain_guard py scripts/guardrail_lookahead.py $C/r3_q38hf_plain_guard.yaml
step r3_train_q38_sft py scripts/train_explicit.py $C/train_q38_sft.yaml
step r3_q38hf_sft_famous py scripts/measure_lookahead.py $C/r3_q38hf_sft_famous.yaml
step r3_q38hf_sft_guard py scripts/guardrail_lookahead.py $C/r3_q38hf_sft_guard.yaml
step r3_train_q38_dpo py scripts/train_explicit.py $C/train_q38_dpo.yaml
step r3_q38hf_dpo_famous py scripts/measure_lookahead.py $C/r3_q38hf_dpo_famous.yaml
step r3_q38hf_dpo_guard py scripts/guardrail_lookahead.py $C/r3_q38hf_dpo_guard.yaml
py scripts/report_lookahead.py $(ls -d results/lookahead_r3_q38hf_*_famous) > results/logs/r3_q38hf_report.log 2>&1
py scripts/round3_report.py > results/logs/round3_report.log 2>&1
echo Q38_DONE
