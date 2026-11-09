# 07 Infrastructure and how to run

## Machine and environment
| Item | Value |
|---|---|
| OS | Ubuntu 22.04 on WSL2 (Windows host); 23 GB RAM and 8 CPUs visible (capped by `.wslconfig` on purpose; do not change) |
| GPU | NVIDIA RTX 3090 Ti, 24 GB, driver 617.42, Ampere SM86 (no FP8/FP4 tensor cores) |
| Python | 3.11 via `uv`, venv `.venv` (`uv run --no-sync python ...` while jobs run) |
| Packages | torch 2.14.0 (CUDA 13.0), transformers 5.20.2, trl 1.17.1, peft 0.21.2, vllm 0.33.0, datasets 5.1.0 |
| Added for QLoRA | bitsandbytes 0.50.2 (`uv add`, no other package changed) |

## vLLM on this machine (hard-won)
- Always `VLLM_USE_FLASHINFER_SAMPLER=0` (FlashInfer's JIT needs nvcc).
- Offline `LLM(...)` needs `max_num_batched_tokens: 2048`: the default 8192-token profile batch fails with
  "CUDA driver error: device not ready / Failed to create GPU mapping" under WSL. `enforce_eager: true` as well.
- Qwen3.5/3.6 (multimodal checkpoints): pass `language_model_only: true` or `limit_mm_per_prompt: {image: 0, video: 0}`.
- **Open blocker: large 4-bit checkpoints in vLLM.** Qwen3.6-35B-A3B AWQ, Qwen3.8-27B INT4 (and so probably Gemma 4 int4) fail
  right after loading, in the weight repack step (`gptq_marlin_repack`, or the Triton W4A16 repack when Marlin is disabled with
  `VLLM_DISABLED_KERNELS=MarlinLinearKernel`), with "CUDA driver error: device not ready"; `dmesg` shows `dxg` ioctl failures.
  It is intermittent: both models loaded once each (17:07 and 22:02 on 11-08) in `vllm serve` mode, then failed repeatedly in
  both offline and server mode. Plain PyTorch on the same GPU allocates 20 GiB and runs long kernels fine, and small models
  (Qwen3-4B) still work in vLLM. Suspects: the WSL GPU paravirtualization state (a `wsl --shutdown` restart from Windows may
  clear it; that ends any running session) or the Windows GPU timeout (TdrDelay). Workaround in place: backend `server`
  (`lm.ServerSampler`) waits for an idle GPU and retries 3 times; QLoRA runs through HF/bitsandbytes instead of vLLM.
- Methods with hooks or adapters (steering, learned tokens, LoRA) run on HF (`lm.HFGreedy`), not vLLM.
- DatedGPT's Llama-2 template adds `<s>` itself: run it on HF (which tokenizes without special tokens).
- Port 8000 belongs to another local service; use other ports.

## Models (HF cache `~/.cache/huggingface/hub`)
| Key | Repo (revision) | Status |
|---|---|---|
| q4, q8 | `Qwen/Qwen3-4B`, `Qwen/Qwen3-8B` | measured |
| q38 | `RedHatAI/Qwen3.8-27B-INT4` (91bd022d) | downloaded; blocked by the vLLM 4-bit load failure |
| g4 | `Intel/gemma-4-31B-it-int4-AutoRound` (a428c96a) | downloaded; same blocker |
| q38hf | `Qwen/Qwen3.8-27B` (bf16, 55 GB) loaded in 4-bit NF4 via HF/bitsandbytes | QLoRA target (`load_in_4bit: true`) |
| dated | `datedgpt/datedgpt-{2013..2021,2024}-instruct` | measured (HF backend) |
| excluded | `openai/gpt-oss-20b` | see `02_decisions.md` |

## Running experiments
- Every script takes a YAML config and writes `results/<run_id>/` with `config.yaml`, `meta.json` (command, git commit,
  timing) and outputs; the command is appended to `results/COMMANDS.log`.
- Queues (`scripts/run_round3.sh`, `scripts/run_round3b.sh MODEL...`) run steps in order; a finished step leaves
  `results/logs/<step>.ok` and is skipped on rerun, so a failed queue is fixed and simply rerun.
- Current grid: `uv run python scripts/make_round3_configs.py MODEL` writes `configs/lookahead/r3/`; `scripts/run_round3b.sh q8`
  trains SFT/DPO and runs every method on famous, TAQA and guardrails; `scripts/round3_report.py` writes the table.
- DatedGPT reference: `scripts/run_dated.sh` (configs from `make_datedgpt_configs.py`), table by `scripts/dated_report.py`.
- Design-v2 queue: `scripts/run_round4.sh q4 q8` (known-filter runs → `make_train_pairs.py` → SFT + DPO → every method with the
  recent-date control → reports). Qwen3.8-27B (`q38hf`, 4-bit NF4 via HF) follows when the GPU allows.
- Tests: `uv run pytest` (record builder and answer classifier).

## Sharing
- GitHub (private): https://github.com/perturbedmuffin/coms4705-lookahead-bias, shared with the team. Work happens on the local
  branch `project`, which tracks `origin/main`: `git pull --rebase` before work, commit, `git push`. (Before 2026-11-09 the repo
  got snapshot commits of a local branch `lookahead`; that branch and the earlier project's branch `main` stay local only.)
- A local read-only web server may be running for the owner's browser agent: `python3 -m http.server 8765 --bind 127.0.0.1`
  from the repo root.
- `.archive/` (git-ignored, 270 MB) holds the earlier project's ignored outputs, awaiting the owner's decision.
