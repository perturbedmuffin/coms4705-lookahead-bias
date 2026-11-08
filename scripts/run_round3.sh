#!/bin/bash
# Round 3 queue: explicit-leak methods x models, each with famous, TAQA and guardrail runs. Usage: scripts/run_round3.sh MODEL [MODEL ...]
cd "$(dirname "$0")/.."
step() { n=$1; shift; [ -f results/logs/$n.ok ] && return 0; echo "START $n $(date +%T)"; if "$@" > results/logs/$n.log 2>&1; then touch results/logs/$n.ok; echo "DONE $n $(date +%T)"; else echo "FAILED $n $(date +%T)"; fi; }
py() { uv run --no-sync python "$@"; }
export VLLM_USE_FLASHINFER_SAMPLER=0
C=configs/lookahead/r3
for m in "$@"; do
  py scripts/make_round3_configs.py "$m" > /dev/null
  step r3_${m}_base_famous py scripts/measure_lookahead.py $C/r3_${m}_base_famous.yaml
  step r3_${m}_base_taqa py scripts/measure_lookahead.py $C/r3_${m}_base_taqa.yaml
  step r3_${m}_plain_guard py scripts/guardrail_lookahead.py $C/r3_${m}_plain_guard.yaml
  for meth in base strict persona fewshot selfcheck persona_selfcheck; do
    [ $meth != base ] && step r3_${m}_${meth}_famous py scripts/measure_lookahead.py $C/r3_${m}_${meth}_famous.yaml
    [ $meth != base ] && step r3_${m}_${meth}_taqa py scripts/measure_lookahead.py $C/r3_${m}_${meth}_taqa.yaml
    step r3_${m}_${meth}_guard py scripts/guardrail_lookahead.py $C/r3_${m}_${meth}_guard.yaml
  done
  step r3_${m}_report py scripts/report_lookahead.py $(ls -d results/lookahead_r3_${m}_*_famous results/lookahead_r3_${m}_*_taqa)
done
echo "ROUND3_DONE $*"
