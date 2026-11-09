#!/bin/bash
# Known-only training data, year-swapped DPO, recent-date control, held-out years. Usage: scripts/run_round4.sh MODEL [MODEL ...]
# Per model: known-filter runs -> training pairs -> SFT + replay and DPO -> every method on famous + TAQA (with the
# recent-date control) and guardrails -> reports. Same step/skip rule as the other queues (results/logs/<step>.ok).
cd "$(dirname "$0")/.."
step() { local n=$1; shift; [ -f results/logs/$n.ok ] && return 0; echo "START $n $(date +%T)"; if "$@" > results/logs/$n.log 2>&1; then touch results/logs/$n.ok; echo "DONE $n $(date +%T)"; else echo "FAILED $n $(date +%T)"; fi; }
py() { uv run --no-sync python "$@"; }
export VLLM_USE_FLASHINFER_SAMPLER=0
C=configs/lookahead/r3
for m in "$@"; do
  py scripts/make_round3_configs.py "$m" > /dev/null
  for style in asof strict persona; do step kf_${m}_$style py scripts/measure_lookahead.py $C/kf_${m}_$style.yaml; done
  step pairs_$m py scripts/make_train_pairs.py $C/pairs_$m.yaml
  step r3_train_${m}_sft py scripts/train_explicit.py $C/train_${m}_sft.yaml
  step r3_train_${m}_dpo py scripts/train_explicit.py $C/train_${m}_dpo.yaml
  step r3_${m}_base_famous py scripts/measure_lookahead.py $C/r3_${m}_base_famous.yaml
  step r3_${m}_base_taqa py scripts/measure_lookahead.py $C/r3_${m}_base_taqa.yaml
  step r3_${m}_plain_guard py scripts/guardrail_lookahead.py $C/r3_${m}_plain_guard.yaml
  for meth in base strict fewshot selfcheck timeline sft dpo; do
    step r3_${m}_${meth}_famous py scripts/measure_lookahead.py $C/r3_${m}_${meth}_famous.yaml
    step r3_${m}_${meth}_taqa py scripts/measure_lookahead.py $C/r3_${m}_${meth}_taqa.yaml
    step r3_${m}_${meth}_guard py scripts/guardrail_lookahead.py $C/r3_${m}_${meth}_guard.yaml
  done
  rm -f results/logs/r3_${m}_report.ok
  step r3_${m}_report py scripts/report_lookahead.py $(ls -d results/lookahead_r3_${m}_*_famous results/lookahead_r3_${m}_*_taqa)
  py scripts/round3_report.py > results/logs/round3_report.log 2>&1
done
echo "ROUND4_DONE $*"
