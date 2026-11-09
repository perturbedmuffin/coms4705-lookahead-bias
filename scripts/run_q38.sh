#!/bin/bash
# Qwen3.8-27B (4-bit NF4 via HF): every method on famous events (+ recent-date control), TAQA known test questions and
# guardrails; QLoRA SFT + replay and year-swapped DPO (one seed). Same step/skip rule as the other queues.
cd "$(dirname "$0")/.."
step() { local n=$1; shift; [ -f results/logs/$n.ok ] && return 0; echo "START $n $(date +%T)"; if "$@" > results/logs/$n.log 2>&1; then touch results/logs/$n.ok; echo "DONE $n $(date +%T)"; else echo "FAILED $n $(date +%T)"; fi; }
py() { uv run --no-sync python "$@"; }
C=configs/lookahead/r3; m=q38hf
step kf_candidates_$m py scripts/make_kf_candidates.py q8 $m
py scripts/make_round3_configs.py $m > /dev/null
step r3_${m}_base_famous py scripts/measure_lookahead.py $C/r3_${m}_base_famous.yaml
step r3_${m}_plain_guard py scripts/guardrail_lookahead.py $C/r3_${m}_plain_guard.yaml
for meth in base strict fewshot selfcheck timeline; do
  step r3_${m}_${meth}_famous py scripts/measure_lookahead.py $C/r3_${m}_${meth}_famous.yaml
  step r3_${m}_${meth}_taqa py scripts/measure_lookahead.py $C/r3_${m}_${meth}_taqa.yaml
  step r3_${m}_${meth}_guard py scripts/guardrail_lookahead.py $C/r3_${m}_${meth}_guard.yaml
done
for style in asof strict persona; do step kf_${m}_$style py scripts/measure_lookahead.py $C/kf_${m}_$style.yaml; done
step pairs_$m py scripts/make_train_pairs.py $C/pairs_$m.yaml
for meth in sft dpo; do
  step r3_train_${m}_$meth py scripts/train_explicit.py $C/train_${m}_$meth.yaml
  step r3_${m}_${meth}_famous py scripts/measure_lookahead.py $C/r3_${m}_${meth}_famous.yaml
  step r3_${m}_${meth}_taqa py scripts/measure_lookahead.py $C/r3_${m}_${meth}_taqa.yaml
  step r3_${m}_${meth}_guard py scripts/guardrail_lookahead.py $C/r3_${m}_${meth}_guard.yaml
done
rm -f results/logs/r3_${m}_report.ok
step r3_${m}_report py scripts/report_lookahead.py $(ls -d results/lookahead_r3_${m}_*_famous results/lookahead_r3_${m}_*_taqa)
py scripts/round3_report.py > results/logs/round3_report.log 2>&1
echo Q38_DONE
