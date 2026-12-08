#!/bin/bash
# Learning-rate sensitivity check (configs from scripts/make_lr_configs.py; see its docstring): Qwen3-4B SFT + replay and DPO at
# about 1/3x and 3x the round-3 rate. Seed 0 of every rate first, then seeds 1-2, so a stopped queue keeps one seed per rate.
# Same step/skip rule as the other queues (results/logs/<step>.ok); each step waits until no other process holds the GPU.
# Usage: setsid nohup scripts/run_lr.sh >> results/logs/run_lr.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.."
gpu_free() { while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do echo "GPU busy, waiting $(date +%T)"; sleep 120; done; }
step() { local n=$1; shift; [ -f results/logs/$n.ok ] && return 0; gpu_free; echo "START $n $(date +%T)"; if "$@" > results/logs/$n.log 2>&1; then touch results/logs/$n.ok; echo "DONE $n $(date +%T)"; else echo "FAILED $n $(date +%T)"; fi; }
py() { uv run --no-sync python "$@"; }
C=configs/lookahead/lr
py scripts/make_lr_configs.py > /dev/null || { echo "CONFIGS FAILED"; exit 1; }
run() {  # train one method / rate / seed, then evaluate it like round 3
  step lr_train_q4_$1 py scripts/train_explicit.py $C/lr_train_q4_$1.yaml
  [ -f results/logs/lr_train_q4_$1.ok ] || return 0
  step lr_q4_$1_famous py scripts/measure_lookahead.py $C/lr_q4_$1_famous.yaml
  step lr_q4_$1_taqa py scripts/measure_lookahead.py $C/lr_q4_$1_taqa.yaml
  step lr_q4_$1_guard py scripts/guardrail_lookahead.py $C/lr_q4_$1_guard.yaml
}
for s in "" _s1 _s2; do for v in sft_lr3e-5 sft_lr3e-4 dpo_lr6e-6 dpo_lr6e-5; do run $v$s; done; done
rm -f results/logs/lr_summaries.ok
step lr_summaries py scripts/report_lookahead.py $(ls -d results/lookahead_lr_q4_*_famous results/lookahead_lr_q4_*_taqa 2>/dev/null)
echo "LR_DONE"
