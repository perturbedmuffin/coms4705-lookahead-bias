#!/bin/bash
# M2 v2 (norm cap, QA in the KL prompts) and its evaluation. Same step/skip rule as run_phase3.sh.
cd "$(dirname "$0")/.."
step() { local n=$1; shift; [ -f results/logs/$n.ok ] && return 0; echo "START $n $(date +%T)"; if "$@" > results/logs/$n.log 2>&1; then touch results/logs/$n.ok; echo "DONE $n $(date +%T)"; else echo "FAILED $n $(date +%T)"; fi; }
py() { uv run --no-sync python "$@"; }
step m2v2_token py scripts/train_asof_token.py configs/lookahead/m2v2_token.yaml
step t_m2v2 py scripts/measure_lookahead.py configs/lookahead/t_m2v2.yaml
step g_m2v2 py scripts/guardrail_lookahead.py configs/lookahead/g_m2v2.yaml
step p_m2v2 py scripts/measure_lookahead.py configs/lookahead/p_m2v2.yaml
step f_m2v2 py scripts/measure_lookahead.py configs/lookahead/f_m2v2.yaml
step r_m2v2 py scripts/rank_lookahead.py configs/lookahead/r_m2v2.yaml
step t_m2v2_interp py scripts/measure_lookahead.py configs/lookahead/t_m2v2_interp.yaml
step report_m2v2 py scripts/report_lookahead.py results/lookahead_t_m2v2 results/lookahead_p_m2v2 results/lookahead_f_m2v2 results/lookahead_t_m2v2_interp
echo M2V2_DONE
