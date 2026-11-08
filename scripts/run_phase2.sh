#!/bin/bash
# Look-ahead Phase 2 queue. A finished step leaves results/logs/<name>.ok and is skipped on rerun.
cd "$(dirname "$0")/.."
step() { n=$1; shift; [ -f results/logs/$n.ok ] && return 0; echo "START $n $(date +%T)"; if "$@" > results/logs/$n.log 2>&1; then touch results/logs/$n.ok; echo "DONE $n $(date +%T)"; else echo "FAILED $n $(date +%T)"; fi; }
step hb_qwen4_all scripts/run_hindsight.sh qwen3-4b-local Qwen/Qwen3-4B all 0.6
step go_qwen354 uv run --no-sync python scripts/measure_lookahead.py configs/lookahead/go_qwen354.yaml
step hb_qwen354_smoke scripts/run_hindsight.sh qwen3.5-4b-local Qwen/Qwen3.5-4B smoke 0.6
step hb_qwen354_all scripts/run_hindsight.sh qwen3.5-4b-local Qwen/Qwen3.5-4B all 0.6
step go_qwen354 uv run --no-sync python scripts/measure_lookahead.py configs/lookahead/go_qwen354.yaml
step go_qwen8 uv run --no-sync python scripts/measure_lookahead.py configs/lookahead/go_qwen8.yaml
echo PHASE2B_DONE
