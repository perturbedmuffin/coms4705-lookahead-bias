# 07 Infrastructure

- **Machine:** RTX 3090 Ti 24 GB, 23 GB RAM, WSL2. Python 3.11 via `uv`; torch 2.14, transformers 5.20, trl 1.17, peft 0.21, vllm 0.33, bitsandbytes 0.50.
- **vLLM quirks:** `VLLM_USE_FLASHINFER_SAMPLER=0`; offline needs `max_num_batched_tokens: 2048` and `enforce_eager`; 4-bit 27B+ checkpoints fail to load ("device not ready") → use HF 4-bit.
- **HF:** methods with adapters/hooks; DatedGPT; Qwen3.8-27B (4-bit NF4).
- **Runs:** one YAML per run → `results/<run_id>/` (config, meta, outputs, summary). Commands in `results/COMMANDS.log`.
- **Queues:** `run_round4.sh` (4B, 8B), `run_seeds.sh`, `run_q38.sh`, `run_grpo.sh` (GRPO 3 seeds + evals + report + page), `run_followups.sh` (strict + adapters) then `run_followups2.sh` (change-year probe, reworded dates; waits for the first), `run_final.sh` (final-report experiments, see `make_final_configs.py`; ~12 h) then `run_final2.sh` (27B change-year probes + `final_report.py`; waits for the first). Follow-up queues wait for a free GPU before every step. Finished steps leave `results/logs/<step>.ok` and are skipped, so a stopped queue resumes: `setsid nohup scripts/run_final.sh >> results/logs/run_final.log 2>&1 < /dev/null &`.
- **Configs:** `make_round3_configs.py MODEL` writes `configs/lookahead/r3/`; `make_followup_configs.py`, `make_followup2_configs.py` and `make_final_configs.py` copy them into `followup/` and `final/`.
- **Timing (3090 Ti):** GRPO 4B ~32-40 min/epoch; adapter eval on HF ~18 min (famous 1, TAQA 13, guardrails 4); base eval on vLLM ~2 min.
- **From Windows:** `wsl.exe -d Ubuntu-22.04 -e bash -lc '...'` (`-e` skips the extra shell that expands `$` too early).
- **Git:** `main` only; commit, `git pull --rebase`, `git push`. Never `--autostash` while queues run (it rewrote a live log and lost a queue marker). Queue logs `results/logs/run_*.log` are untracked.
- **Tests:** `uv run pytest`.
- **LaTeX:** no TeX locally (installing a downloaded TeX binary was blocked by the permission classifier); compile the milestone on Overleaf.
