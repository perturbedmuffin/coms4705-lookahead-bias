#!/bin/bash
# RLVR pilot on Qwen3-4B: TEMPO-style GRPO (scripts/train_grpo.py), 3 training seeds; each is evaluated on famous, TAQA (with the
# recent-date control) and guardrails, like SFT/DPO. Reports after seed 0 and at the end, then the page.
# Usage: scripts/run_grpo.sh. Same step/skip rule as the other queues (results/logs/<step>.ok).
cd "$(dirname "$0")/.."
step() { local n=$1; shift; [ -f results/logs/$n.ok ] && return 0; echo "START $n $(date +%T)"; if "$@" > results/logs/$n.log 2>&1; then touch results/logs/$n.ok; echo "DONE $n $(date +%T)"; else echo "FAILED $n $(date +%T)"; fi; }
py() { uv run --no-sync python "$@"; }
export VLLM_USE_FLASHINFER_SAMPLER=0
C=configs/lookahead/r3
m=q4
report() {  # re-score every q4 famous/TAQA run, then the cross-model tables
  rm -f results/logs/$1.ok
  step $1 py scripts/report_lookahead.py $(ls -d results/lookahead_r3_${m}_*_famous results/lookahead_r3_${m}_*_taqa)
  py scripts/round3_report.py > results/logs/round3_report.log 2>&1
}
py scripts/make_round3_configs.py $m > /dev/null
for n in grpo grpo_s1 grpo_s2; do
  step r3_train_${m}_$n py scripts/train_grpo.py $C/train_${m}_$n.yaml
  step r3_${m}_${n}_famous py scripts/measure_lookahead.py $C/r3_${m}_${n}_famous.yaml
  step r3_${m}_${n}_taqa py scripts/measure_lookahead.py $C/r3_${m}_${n}_taqa.yaml
  step r3_${m}_${n}_guard py scripts/guardrail_lookahead.py $C/r3_${m}_${n}_guard.yaml
  [ $n = grpo ] && report r3_${m}_grpo_report0
done
report r3_${m}_grpo_report
step r3_${m}_grpo_site py scripts/build_site.py
echo "GRPO_DONE"
