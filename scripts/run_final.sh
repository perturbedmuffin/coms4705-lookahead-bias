#!/bin/bash
# Final-report experiments (configs and notes from scripts/make_final_configs.py; see its docstring), in priority order so a
# stopped queue keeps the most useful results: the fast inference runs (second probe wording, supplied change year on 4B/8B,
# HF backend control), GRPO seed 0 of each variant, supplied change year on 27B, GRPO seeds 1-2, then summaries.
# Same step/skip rule as the other queues (results/logs/<step>.ok); each step waits until no other process holds the GPU.
# Usage: setsid nohup scripts/run_final.sh >> results/logs/run_final.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.."
gpu_free() { while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do echo "GPU busy, waiting $(date +%T)"; sleep 120; done; }
step() { local n=$1; shift; [ -f results/logs/$n.ok ] && return 0; gpu_free; echo "START $n $(date +%T)"; if "$@" > results/logs/$n.log 2>&1; then touch results/logs/$n.ok; echo "DONE $n $(date +%T)"; else echo "FAILED $n $(date +%T)"; fi; }
py() { uv run --no-sync python "$@"; }
export VLLM_USE_FLASHINFER_SAMPLER=0
C=configs/lookahead/final
py scripts/make_final_configs.py > /dev/null || { echo "CONFIGS FAILED"; exit 1; }
grpo() {  # train one GRPO variant and seed, then evaluate it like round 3
  step fin_train_q4_$1 py scripts/train_grpo.py $C/fin_train_q4_$1.yaml
  [ -f results/logs/fin_train_q4_$1.ok ] || return 0
  step fin_q4_$1_famous py scripts/measure_lookahead.py $C/fin_q4_$1_famous.yaml
  step fin_q4_$1_taqa py scripts/measure_lookahead.py $C/fin_q4_$1_taqa.yaml
  step fin_q4_$1_guard py scripts/guardrail_lookahead.py $C/fin_q4_$1_guard.yaml
}
given() { for n in year name; do for ds in famous taqa; do step fin_$1_given${n}_$ds py scripts/measure_lookahead.py $C/fin_$1_given${n}_$ds.yaml; done; done; }
for m in q4 q8; do step fin_${m}_changeyear2 py scripts/change_year_probe.py $C/fin_${m}_changeyear2.yaml; done
for m in q4 q8; do given $m; done
for m in q4 q8; do
  for ds in famous taqa; do step fin_${m}_basehf_$ds py scripts/measure_lookahead.py $C/fin_${m}_basehf_$ds.yaml; done
  step fin_${m}_plainhf_guard py scripts/guardrail_lookahead.py $C/fin_${m}_plainhf_guard.yaml
done
for v in grpo_mixed grpo_graded grpo_long; do grpo $v; done
given q38hf
for s in _s1 _s2; do for v in grpo_mixed grpo_graded grpo_long; do grpo $v$s; done; done
rm -f results/logs/fin_summaries.ok
step fin_summaries py scripts/report_lookahead.py $(ls -d results/lookahead_fin_q*_famous results/lookahead_fin_q*_taqa 2>/dev/null)
echo "FINAL_DONE"
