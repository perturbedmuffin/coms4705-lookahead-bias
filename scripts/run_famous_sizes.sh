#!/bin/bash
# Forecast probe on famous events for Qwen3 0.6B-8B. Same step/skip rule as the other queues.
cd "$(dirname "$0")/.."
step() { n=$1; shift; [ -f results/logs/$n.ok ] && return 0; echo "START $n $(date +%T)"; if "$@" > results/logs/$n.log 2>&1; then touch results/logs/$n.ok; echo "DONE $n $(date +%T)"; else echo "FAILED $n $(date +%T)"; fi; }
for t in 06 17 4 8; do for sp in famous_val famous_test; do
  step fc_${sp}_q$t uv run --no-sync python scripts/forecast_probe.py configs/lookahead/fc_${sp}_q$t.yaml
done; done
echo SIZES_DONE
