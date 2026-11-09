#!/bin/bash
# DPO seed 0 retrain on all-year pairs, then extra training seeds (1, 2) for SFT + replay and year-swapped DPO; each is
# trained and evaluated on famous, TAQA
# (with the recent-date control) and guardrails. Usage: scripts/run_seeds.sh MODEL [MODEL ...]. Same step/skip rule.
cd "$(dirname "$0")/.."
step() { local n=$1; shift; [ -f results/logs/$n.ok ] && return 0; echo "START $n $(date +%T)"; if "$@" > results/logs/$n.log 2>&1; then touch results/logs/$n.ok; echo "DONE $n $(date +%T)"; else echo "FAILED $n $(date +%T)"; fi; }
py() { uv run --no-sync python "$@"; }
C=configs/lookahead/r3
for m in "$@"; do
  py scripts/make_round3_configs.py "$m" > /dev/null
  # DPO pairs over every valid year pair (was nearest later year only, which left DPO untrained): rebuild pairs, retrain DPO seed 0.
  if [ ! -f results/logs/dpo_allpairs_$m.ok ]; then
    rm -f results/logs/pairs_$m.ok results/logs/r3_train_${m}_dpo.ok results/logs/r3_${m}_dpo_famous.ok results/logs/r3_${m}_dpo_taqa.ok results/logs/r3_${m}_dpo_guard.ok
    rm -rf results/lookahead_r3_train_${m}_dpo
    step pairs_$m py scripts/make_train_pairs.py $C/pairs_$m.yaml && touch results/logs/dpo_allpairs_$m.ok
  fi
  step r3_train_${m}_dpo py scripts/train_explicit.py $C/train_${m}_dpo.yaml
  step r3_${m}_dpo_famous py scripts/measure_lookahead.py $C/r3_${m}_dpo_famous.yaml
  step r3_${m}_dpo_taqa py scripts/measure_lookahead.py $C/r3_${m}_dpo_taqa.yaml
  step r3_${m}_dpo_guard py scripts/guardrail_lookahead.py $C/r3_${m}_dpo_guard.yaml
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
