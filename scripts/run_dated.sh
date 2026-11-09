#!/bin/bash
# DatedGPT no-leak reference runs (configs from scripts/make_datedgpt_configs.py). Same step/skip rule as the other queues.
cd "$(dirname "$0")/.."
step() { local n=$1; shift; [ -f results/logs/$n.ok ] && return 0; echo "START $n $(date +%T)"; if "$@" > results/logs/$n.log 2>&1; then touch results/logs/$n.ok; echo "DONE $n $(date +%T)"; else echo "FAILED $n $(date +%T)"; fi; }
uv run --no-sync python scripts/make_datedgpt_configs.py > /dev/null
for f in configs/lookahead/dated/*.yaml; do n=$(basename $f .yaml); step $n uv run --no-sync python scripts/measure_lookahead.py $f; done
uv run --no-sync python scripts/report_lookahead.py $(ls -d results/lookahead_dated_*) > results/logs/dated_report.log 2>&1
echo DATED_DONE
