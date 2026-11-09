#!/bin/bash
# Extra training seeds (1, 2) for SFT + replay and year-swapped DPO; each seed is trained and evaluated on famous, TAQA
# (with the recent-date control) and guardrails. Usage: scripts/run_seeds.sh MODEL [MODEL ...]. Same step/skip rule.
cd "$(dirname "$0")/.."
step() { n=$1; shift; [ -f results/logs/$n.ok ] && return 0; echo "START $n $(date +%T)"; if "$@" > results/logs/$n.log 2>&1; then touch results/logs/$n.ok; echo "DONE $n $(date +%T)"; else echo "FAILED $n $(date +%T)"; fi; }
py() { uv run --no-sync python "$@"; }
C=configs/lookahead/r3
for m in "$@"; do
  py scripts/make_round3_configs.py "$m" > /dev/null
  for meth in sft dpo; do for seed in 1 2; do
    n=${meth}_s$seed
    step r3_train_${m}_$n py scripts/train_explicit.py $C/train_${m}_$n.yaml
    step r3_${m}_${n}_famous py scripts/measure_lookahead.py $C/r3_${m}_${n}_famous.yaml
    step r3_${m}_${n}_taqa py scripts/measure_lookahead.py $C/r3_${m}_${n}_taqa.yaml
    step r3_${m}_${n}_guard py scripts/guardrail_lookahead.py $C/r3_${m}_${n}_guard.yaml
  done; done
  rm -f results/logs/r3_${m}_report.ok
  step r3_${m}_report py scripts/report_lookahead.py $(ls -d results/lookahead_r3_${m}_*_famous results/lookahead_r3_${m}_*_taqa)
  py scripts/round3_report.py > results/logs/round3_report.log 2>&1
done
echo "SEEDS_DONE $*"
