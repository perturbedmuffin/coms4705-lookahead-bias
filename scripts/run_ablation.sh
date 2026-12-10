#!/bin/bash
# Ablations of the two best methods (configs and pair files from scripts/make_ablation_configs.py; see its docstring): the strict
# instruction on Qwen3-4B and Qwen3-8B (prompt only, fast), then Qwen3-4B SFT + replay variants, seed 0 of every variant first, then
# seeds 1-2, so a stopped queue keeps one seed per variant. Same step/skip rule as the other queues (results/logs/<step>.ok).
# Each step waits until the GPU holds under 6 GB: in WSL, --query-compute-apps now also lists Windows desktop apps.
# Usage: setsid nohup scripts/run_ablation.sh >> results/logs/run_ablation.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.."
gpu_free() { while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 6000 ]; do echo "GPU busy, waiting $(date +%T)"; sleep 120; done; }
step() { local n=$1; shift; [ -f results/logs/$n.ok ] && return 0; gpu_free; echo "START $n $(date +%T)"; if "$@" > results/logs/$n.log 2>&1; then touch results/logs/$n.ok; echo "DONE $n $(date +%T)"; else echo "FAILED $n $(date +%T)"; fi; }
py() { uv run --no-sync python "$@"; }
C=configs/lookahead/abl
py scripts/make_ablation_configs.py > /dev/null || { echo "CONFIGS FAILED"; exit 1; }
for m in q4 q8; do
  for v in strict_nodate strict_noyear strict_early strict_late; do
    step abl_${m}_${v}_famous py scripts/measure_lookahead.py $C/abl_${m}_${v}_famous.yaml
    step abl_${m}_${v}_taqa py scripts/measure_lookahead.py $C/abl_${m}_${v}_taqa.yaml
    step abl_${m}_${v}_guard py scripts/guardrail_lookahead.py $C/abl_${m}_${v}_guard.yaml
  done
done
run() {  # train one SFT variant / seed, then evaluate it like round 3
  step abl_train_q4_sft_$1 py scripts/train_explicit.py $C/abl_train_q4_sft_$1.yaml
  [ -f results/logs/abl_train_q4_sft_$1.ok ] || return 0
  step abl_q4_sft_$1_famous py scripts/measure_lookahead.py $C/abl_q4_sft_$1_famous.yaml
  step abl_q4_sft_$1_taqa py scripts/measure_lookahead.py $C/abl_q4_sft_$1_taqa.yaml
  step abl_q4_sft_$1_guard py scripts/guardrail_lookahead.py $C/abl_q4_sft_$1_guard.yaml
}
for s in "" _s1 _s2; do for v in noreplay random famousonly taqaonly; do run $v$s; done; done
rm -f results/logs/abl_summaries.ok results/logs/abl_report.ok
step abl_summaries py scripts/report_lookahead.py $(ls -d results/lookahead_abl_*_famous results/lookahead_abl_*_taqa 2>/dev/null)
step abl_report py scripts/ablation_report.py
echo "ABLATION_DONE"
