#!/bin/bash
# Final-report follow-ups 2 and 3 (configs from scripts/make_followup2_configs.py), after follow-up 1 (run_followups.sh) exits:
# a smoke run, the change-year probe (base Qwen3-4B and 8B, vLLM), reworded dates on the base models (vLLM), then on the seed-0
# adapters (HF), then summaries and results/lookahead_followups.md. Same step/skip rule as the other queues (results/logs/<step>.ok).
# Each step waits until no other process holds the GPU (the owner's jobs come first).
# Usage: setsid nohup scripts/run_followups2.sh >> results/logs/run_followups2.log 2>&1 &
while pgrep -xf "/bin/bash scripts/run_followups.sh" >/dev/null; do sleep 120; done
cd "$(dirname "$0")/.."
gpu_free() { while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do echo "GPU busy, waiting $(date +%T)"; sleep 120; done; }
step() { local n=$1; shift; [ -f results/logs/$n.ok ] && return 0; gpu_free; echo "START $n $(date +%T)"; if "$@" > results/logs/$n.log 2>&1; then touch results/logs/$n.ok; echo "DONE $n $(date +%T)"; else echo "FAILED $n $(date +%T)"; fi; }
py() { uv run --no-sync python "$@"; }
export VLLM_USE_FLASHINFER_SAMPLER=0
C=configs/lookahead/followup
V="indec dateis suffix"
py scripts/make_followup2_configs.py > /dev/null
# Smoke: a few prompts through each new path (probe on vLLM, a reworded prompt on an HF adapter); stop if either fails.
step fu2_smoke_probe py scripts/change_year_probe.py $C/fu_q4_changeyear.yaml --limit 20 --run-id lookahead_smoke_fu_changeyear
step fu2_smoke_reworded py scripts/measure_lookahead.py $C/fu_q4_sft_indec_famous.yaml --limit 2 --run-id lookahead_smoke_fu_q4_sft_indec_famous
[ -f results/logs/fu2_smoke_probe.ok ] && [ -f results/logs/fu2_smoke_reworded.ok ] || { echo "SMOKE FAILED, stopping"; exit 1; }
for m in q4 q8; do step fu_${m}_changeyear py scripts/change_year_probe.py $C/fu_${m}_changeyear.yaml; done
for v in $V; do for m in q4 q8; do for ds in famous taqa; do
  step fu_${m}_base_${v}_${ds} py scripts/measure_lookahead.py $C/fu_${m}_base_${v}_${ds}.yaml
done; done; done
for v in $V; do for mm in q4_sft q4_dpo q4_grpo q8_sft q8_dpo; do for ds in famous taqa; do
  step fu_${mm}_${v}_${ds} py scripts/measure_lookahead.py $C/fu_${mm}_${v}_${ds}.yaml
done; done; done
rm -f results/logs/fu2_summaries.ok; step fu2_summaries py scripts/report_lookahead.py $(ls -d results/lookahead_fu_q[48]_*_{indec,dateis,suffix}_{famous,taqa} 2>/dev/null)
rm -f results/logs/fu2_report.ok; step fu2_report py scripts/followup_report.py
echo "FOLLOWUP2_DONE"
