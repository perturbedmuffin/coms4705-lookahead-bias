# 07 Infrastructure and how to run

## Machine and environment
| Item | Value |
|---|---|
| OS | Ubuntu 22.04 on WSL2 (Windows host); 23 GB RAM and 8 CPUs visible (capped by `.wslconfig` on purpose; do not change) |
| GPU | NVIDIA RTX 3090 Ti, 24 GB, driver 617.42, Ampere SM86 (no FP8/FP4 tensor cores) |
| Python | 3.11 via `uv`, venv `.venv` (`uv run --no-sync python ...` while jobs run) |
| Packages | torch 2.14.0 (CUDA 13.0), transformers 5.20.2, trl 1.17.1, peft 0.21.2, vllm 0.33.0, datasets 5.1.0 |
| Not installed | bitsandbytes (needed for QLoRA), statsmodels |

## vLLM on this machine (hard-won)
- Always `VLLM_USE_FLASHINFER_SAMPLER=0` (FlashInfer's JIT needs nvcc).
- Offline `LLM(...)` needs `max_num_batched_tokens: 2048`: the default 8192-token profile batch fails with
  "CUDA driver error: device not ready / Failed to create GPU mapping" under WSL. `enforce_eager: true` as well.
- Qwen3.5/3.6 (multimodal checkpoints): pass `language_model_only: true` or `limit_mm_per_prompt: {image: 0, video: 0}`.
- **Open:** `hyperhuzaifa/Qwen3.6-35B-A3B-W4A16-AWQ` loads as a `vllm serve` server (worked once, 2.8 GiB KV cache) but the
  offline `LLM` path fails during the Marlin MoE weight repack ("device not ready"), reproducibly. Next step: run 4-bit MoE
  models through a local server instead of offline mode.
- Methods with hooks or adapters (steering, learned tokens, LoRA) run on HF (`lm.HFGreedy`), not vLLM.
- DatedGPT's Llama-2 template adds `<s>` itself: run it on HF (which tokenizes without special tokens).
- Port 8000 belongs to another local service; use other ports.

## Models (HF cache `~/.cache/huggingface/hub`)
| Key | Repo (revision) | Status |
|---|---|---|
| q4, q8 | `Qwen/Qwen3-4B`, `Qwen/Qwen3-8B` | measured |
| q36 | `hyperhuzaifa/Qwen3.6-35B-A3B-W4A16-AWQ` (0cb4bb6c) | load failure offline (above) |
| q38 | `RedHatAI/Qwen3.8-27B-INT4` (91bd022d) | downloaded, queued |
| g4 | `Intel/gemma-4-31B-it-int4-AutoRound` (a428c96a) | downloaded, queued |
| dated | `datedgpt/datedgpt-{2013..2021,2024}-instruct` | downloading |
| excluded | `openai/gpt-oss-20b` | see `02_decisions.md` |

## Running experiments
- Every script takes a YAML config and writes `results/<run_id>/` with `config.yaml`, `meta.json` (command, git commit,
  timing) and outputs; the command is appended to `results/COMMANDS.log`.
- Queues (`scripts/run_round3.sh`, `scripts/run_round3b.sh MODEL...`) run steps in order; a finished step leaves
  `results/logs/<step>.ok` and is skipped on rerun, so a failed queue is fixed and simply rerun.
- Current grid: `uv run python scripts/make_round3_configs.py MODEL` writes `configs/lookahead/r3/`; `scripts/run_round3b.sh q8`
  trains SFT/DPO and runs every method on famous, TAQA and guardrails; `scripts/round3_report.py` writes the table.
- DatedGPT reference: `scripts/make_datedgpt_configs.py` writes `configs/lookahead/dated/` (runner not yet queued).
- Tests: `uv run pytest` (record builder and answer classifier).

## Sharing
- GitHub (private): https://github.com/perturbedmuffin/coms4705-lookahead-bias. Pushed as snapshot commits of the local
  branch `lookahead` (built with `git commit-tree` so the old project's history is not published). Each new snapshot is a
  child of the previous one. Collaborators are added by the owner.
- A local read-only web server may be running for the owner's browser agent: `python3 -m http.server 8765 --bind 127.0.0.1`
  from the repo root.
- `.archive/` (git-ignored, 270 MB) holds the earlier project's ignored outputs, awaiting the owner's decision.
