#!/bin/bash
# After scripts/run_final.sh exits: both change-year probe wordings on Qwen3.8-27B (HF 4-bit), only on the answers in its
# supplied-year notes, then the final report tables. Same step/skip rule as the other queues (results/logs/<step>.ok).
# Usage: setsid nohup scripts/run_final2.sh >> results/logs/run_final2.log 2>&1 < /dev/null &
while pgrep -xf "/bin/bash scripts/run_final.sh" >/dev/null; do sleep 120; done
cd "$(dirname "$0")/.."
gpu_free() { while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do echo "GPU busy, waiting $(date +%T)"; sleep 120; done; }
step() { local n=$1; shift; [ -f results/logs/$n.ok ] && return 0; gpu_free; echo "START $n $(date +%T)"; if "$@" > results/logs/$n.log 2>&1; then touch results/logs/$n.ok; echo "DONE $n $(date +%T)"; else echo "FAILED $n $(date +%T)"; fi; }
py() { uv run --no-sync python "$@"; }
C=configs/lookahead/final
py scripts/make_final_configs.py > /dev/null || { echo "CONFIGS FAILED"; exit 1; }
step fin_q38hf_changeyear py scripts/change_year_probe.py $C/fin_q38hf_changeyear.yaml
step fin_q38hf_changeyear2 py scripts/change_year_probe.py $C/fin_q38hf_changeyear2.yaml
rm -f results/logs/fin_report.ok
step fin_report py scripts/final_report.py
echo "FINAL2_DONE"
