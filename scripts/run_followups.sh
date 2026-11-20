#!/bin/bash
# Final-report follow-up 1: strict prompt + trained adapters (configs from scripts/make_followup_configs.py). Seed 0 of every
# adapter first, then seeds 1 and 2; summaries after each pass. Same step/skip rule as the other queues (results/logs/<step>.ok).
# Each step waits until no other process holds the GPU (the owner's jobs come first).
# Usage: setsid nohup scripts/run_followups.sh >> results/logs/run_followups.log 2>&1 &
cd "$(dirname "$0")/.."
gpu_free() { while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do echo "GPU busy, waiting $(date +%T)"; sleep 120; done; }
step() { local n=$1; shift; [ -f results/logs/$n.ok ] && return 0; gpu_free; echo "START $n $(date +%T)"; if "$@" > results/logs/$n.log 2>&1; then touch results/logs/$n.ok; echo "DONE $n $(date +%T)"; else echo "FAILED $n $(date +%T)"; fi; }
py() { uv run --no-sync python "$@"; }
export VLLM_USE_FLASHINFER_SAMPLER=0
C=configs/lookahead/followup
summarize() { rm -f results/logs/$1.ok; step $1 py scripts/report_lookahead.py $(ls -d results/lookahead_fu_*_strict_famous results/lookahead_fu_*_strict_taqa 2>/dev/null); }
py scripts/make_followup_configs.py > /dev/null
for s in "" _s1 _s2; do
  for mm in q4_sft q4_dpo q4_grpo q8_sft q8_dpo; do
    n=fu_${mm}${s}_strict
    step ${n}_famous py scripts/measure_lookahead.py $C/${n}_famous.yaml
    step ${n}_taqa py scripts/measure_lookahead.py $C/${n}_taqa.yaml
    step ${n}_guard py scripts/guardrail_lookahead.py $C/${n}_guard.yaml
  done
  summarize fu_strict_report${s:-_s0}
done
echo "FOLLOWUP1_DONE"
