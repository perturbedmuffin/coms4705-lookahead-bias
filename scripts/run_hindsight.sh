#!/bin/bash
# Usage: scripts/run_hindsight.sh KEY HF_MODEL PHASE [GPU_FRACTION]. PHASE: smoke or all. Self-hosted only: provider "remote" is this local vLLM server.
# Default: reduced tier from the repo's own driver (65 dates, 4 arms, 1 rep, LAP 10), non-thinking, fp16 (paper section 7: pin these).
# Overrides: HB_SERVE_FLAGS replaces the serving flags after the model name; HB_REPS=N runs the 65-date window with N reps;
# HB_URL points the runner at another endpoint (e.g. scripts/hb_proxy.py, which applies a prompt-level method).
set -euo pipefail
KEY=$1; MODEL=$2; PHASE=$3; FRAC=${4:-0.7}; DTYPE=${HB_DTYPE:-float16}
ROOT=$(cd "$(dirname "$0")/.." && pwd); H=$ROOT/data/external/hindsightbench/hindsight; OUT=$ROOT/results/lookahead_hb_$KEY; mkdir -p "$OUT"
export VLLM_USE_FLASHINFER_SAMPLER=0 REMOTE_VLLM_URL=${HB_URL:-http://localhost:8019/v1} HINDSIGHT_ROOT=$ROOT/data/external/hindsightbench HINDSIGHT_PY=$ROOT/.venv/bin/python
printf '%s\t%s\t%s\t%s\n' "$(date '+%F %T')" "$(git -C "$ROOT" rev-parse --short HEAD)" "lookahead_hb_$KEY" "HB_SERVE_FLAGS='${HB_SERVE_FLAGS:-}' HB_REPS=${HB_REPS:-} HB_URL=${HB_URL:-} scripts/run_hindsight.sh $*" >> "$ROOT/results/COMMANDS.log"
grep -q "^$KEY:" "$H/models.yaml" || echo "$KEY: {provider: remote, tier: reduced, sampling: \"temp 0.2\", quant: $DTYPE, notes: \"local vLLM; flags in results/lookahead_hb_$KEY\"}" >> "$H/models.yaml"
FLAGS=${HB_SERVE_FLAGS:-"--dtype $DTYPE --gpu-memory-utilization $FRAC --max-model-len 24000 --generation-config vllm --enforce-eager --default-chat-template-kwargs {\"enable_thinking\":false}"}
echo "$FLAGS" > "$OUT/serve_flags_$PHASE.txt"
# shellcheck disable=SC2086
"$ROOT/.venv/bin/vllm" serve "$MODEL" --served-model-name "$KEY" --port 8019 --seed 0 $FLAGS > "$OUT/serve_$PHASE.log" 2>&1 &
SERVER=$!; trap 'kill $SERVER 2>/dev/null || true' EXIT
for _ in $(seq 240); do curl -sf localhost:8019/health >/dev/null && break; kill -0 $SERVER || { echo "server exited"; tail -5 "$OUT/serve_$PHASE.log"; exit 1; }; sleep 5; done
curl -sf localhost:8019/health >/dev/null || { echo "server not ready"; exit 1; }
RUN=("$HINDSIGHT_PY" "$H/scripts/run_bench_model.py" --provider remote --model "$KEY")
if [ "$PHASE" = smoke ]; then
  "$H/run_bench.sh" "$KEY" smoke 2>&1 | tee "$OUT/smoke.log"
else
  if [ -n "${HB_REPS:-}" ]; then
    "${RUN[@]}" --job arms --windows-only --reps "$HB_REPS" --lap-reps 10 --arm-max-tokens 8192 2>&1 | tee "$OUT/arms.log"
    "${RUN[@]}" --job probes --windows-only --reps "$HB_REPS" --lap-reps 10 --arm-max-tokens 8192 2>&1 | tee "$OUT/probes.log"
  else
    "$H/run_bench.sh" "$KEY" arms 2>&1 | tee "$OUT/arms.log"
    "$H/run_bench.sh" "$KEY" probes 2>&1 | tee "$OUT/probes.log"
  fi
  uv run --no-sync --with statsmodels python "$H/scripts/analyze_bench_row.py" --model "$KEY" 2>&1 | tee "$OUT/analyze.log"  # not make_bench_rows: this row stays out of their leaderboard
  cp "$H/outputs/bench/$KEY/${KEY}_row.json" "$OUT/row.json"
fi
