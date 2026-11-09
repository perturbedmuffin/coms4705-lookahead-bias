#!/bin/bash
# Look-ahead Phases 3-4 queue on Qwen3-4B. A finished step leaves results/logs/<name>.ok and is skipped on rerun.
cd "$(dirname "$0")/.."
step() { local n=$1; shift; [ -f results/logs/$n.ok ] && return 0; echo "START $n $(date +%T)"; if "$@" > results/logs/$n.log 2>&1; then touch results/logs/$n.ok; echo "DONE $n $(date +%T)"; else echo "FAILED $n $(date +%T)"; fi; }
py() { uv run --no-sync python "$@"; }
step paraphrase_test py scripts/paraphrase_questions.py configs/lookahead/paraphrase_test.yaml
step m3_lora py scripts/train_lora_sft.py configs/lookahead/m3_lora.yaml
step m1_vectors py scripts/steer_vector.py configs/lookahead/m1_vectors.yaml
step m2_token py scripts/train_asof_token.py configs/lookahead/m2_token.yaml
echo PHASE3A_DONE  # part a
# Phase 3b: M1 sweep on val, pick M1, then every Phase 4 run on test.
step val_base_hf py scripts/measure_lookahead.py configs/lookahead/val_base_hf.yaml
for L in 9 18 27; do for a in 0.1 0.25 0.5; do step val_m1_L${L}_a$a py scripts/measure_lookahead.py configs/lookahead/val_m1_L${L}_a$a.yaml; done; done
step report_val py scripts/report_lookahead.py results/lookahead_val_base_hf $(ls -d results/lookahead_val_m1_L* 2>/dev/null)
step configs_test py scripts/make_phase4_configs.py test
for m in base m0_strict m1 m2 m3; do
  step t_$m py scripts/measure_lookahead.py configs/lookahead/t_$m.yaml
  step p_$m py scripts/measure_lookahead.py configs/lookahead/p_$m.yaml
  step f_$m py scripts/measure_lookahead.py configs/lookahead/f_$m.yaml
  step r_$m py scripts/rank_lookahead.py configs/lookahead/r_$m.yaml
  step g_$m py scripts/guardrail_lookahead.py configs/lookahead/g_$m.yaml
done
step t_m2_interp py scripts/measure_lookahead.py configs/lookahead/t_m2_interp.yaml
step g_m0_asof py scripts/guardrail_lookahead.py configs/lookahead/g_m0_asof.yaml
step report_test py scripts/report_lookahead.py $(for m in base m0_strict m1 m2 m3; do echo results/lookahead_t_$m results/lookahead_p_$m results/lookahead_f_$m; done) results/lookahead_t_m2_interp
echo PHASE4_DONE
step phase4_report py scripts/phase4_report.py
step site py scripts/build_site.py
echo ALL_DONE
