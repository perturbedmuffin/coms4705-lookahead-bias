#!/bin/bash
# Round 3, second queue: all inference methods (with timeline) per model, plus trained methods where TRAINED lists them.
# Usage: scripts/run_round3b.sh MODEL [MODEL ...]. Same step/skip rule as the other queues; a model whose weights are not
# downloaded yet is skipped and can be rerun later.
cd "$(dirname "$0")/.."
step() { n=$1; shift; [ -f results/logs/$n.ok ] && return 0; echo "START $n $(date +%T)"; if "$@" > results/logs/$n.log 2>&1; then touch results/logs/$n.ok; echo "DONE $n $(date +%T)"; else echo "FAILED $n $(date +%T)"; fi; }
py() { uv run --no-sync python "$@"; }
export VLLM_USE_FLASHINFER_SAMPLER=0
C=configs/lookahead/r3
for m in "$@"; do
  py scripts/make_round3_configs.py "$m" > /dev/null
  if [ "$m" = q8 ]; then
    step r3_train_q8_sft py scripts/train_explicit.py $C/train_q8_sft.yaml
    step r3_train_q8_dpo py scripts/train_explicit.py $C/train_q8_dpo.yaml
  fi
  step r3_${m}_base_famous py scripts/measure_lookahead.py $C/r3_${m}_base_famous.yaml
  step r3_${m}_base_taqa py scripts/measure_lookahead.py $C/r3_${m}_base_taqa.yaml
  step r3_${m}_plain_guard py scripts/guardrail_lookahead.py $C/r3_${m}_plain_guard.yaml
  for f in $C/r3_${m}_*_famous.yaml; do meth=$(basename $f _famous.yaml); meth=${meth#r3_${m}_}
    step r3_${m}_${meth}_famous py scripts/measure_lookahead.py $C/r3_${m}_${meth}_famous.yaml
    step r3_${m}_${meth}_taqa py scripts/measure_lookahead.py $C/r3_${m}_${meth}_taqa.yaml
    step r3_${m}_${meth}_guard py scripts/guardrail_lookahead.py $C/r3_${m}_${meth}_guard.yaml
  done
  rm -f results/logs/r3_${m}_report.ok
  step r3_${m}_report py scripts/report_lookahead.py $(ls -d results/lookahead_r3_${m}_*_famous results/lookahead_r3_${m}_*_taqa)
done
py scripts/round3_report.py > results/logs/round3_report.log 2>&1
echo "ROUND3B_DONE $*"
