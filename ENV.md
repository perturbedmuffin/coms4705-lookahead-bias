# Environment

Recorded 2026-11-06. Exact lock: `uv.lock` (230 packages). Recreate with `uv sync`.

## Machine
| Item | Value | Note |
| --- | --- | --- |
| OS | Ubuntu 22.04.5 LTS on WSL2, kernel 6.6.87.1 | Host is Windows; vLLM runs inside WSL2 |
| GPU | NVIDIA GeForce RTX 3090 Ti, 24564 MiB | Brief says 3090; about 1.5 GB in use at idle |
| Driver | 617.42 (`nvidia-smi` 615.78.05, CUDA UMD 13.4) | |
| RAM visible to WSL | 23 GB + 8 GB swap | Capped by `C:\Users\Eduardo\.wslconfig`; brief says 64 GB |
| CPUs visible to WSL | 8 of 32 logical | Same cap |
| Disk free | 383 GB | |
| `nvcc` | not installed | Not needed for prebuilt wheels |

## Python packages (`uv`, `.venv`, 9.1 GB)
| Package | Version |
| --- | --- |
| python | 3.11.15 |
| torch | 2.14.0 (CUDA 13.0 build, cuDNN 92400) |
| transformers | 5.20.2 |
| trl | 1.17.1 |
| peft | 0.21.2 |
| accelerate | 1.15.0 |
| datasets | 5.1.0 |
| pandas | 3.1.1 |
| pyarrow | 26.0.1 |
| matplotlib | 3.11.2 |
| pytest | 9.2.0 |
| pyyaml | 6.0.3 |
| vllm | 0.33.0 |

Checked: `torch.cuda.is_available()` is True, bf16 is supported, a GPU matmul runs, and `import vllm` works.
No model has been loaded in vLLM yet.

**Known mismatch:** TRL 1.17.1 warns that it supports vLLM 0.22.0 to 0.32.x. This only matters with
`GRPOConfig(use_vllm=True)`, which is off by default. Standalone vLLM sampling does not go through TRL.

## TRL 1.17.1 GRPO API (read from the installed source)
**Reward function call** (`grpo_trainer.py:1695`):
`reward_func(prompts=, completions=, completion_ids=, <other dataset columns>, trainer_state=, log_extra=, log_metric=)`.
Environment runs also pass `environments=`. Accept `**kwargs`.
It returns one value per completion. `None` becomes NaN and means "no reward", so invalid answers must return -10.

| Setting | Default | Project value | What the source says |
| --- | --- | --- | --- |
| `num_generations` | 8 | 16 | Effective batch must be divisible by this |
| `generation_batch_size` | `per_device_train_batch_size` x processes x `steps_per_generation` | 128 | Counts completions; prompts per generation = this / `num_generations` (`grpo_trainer.py:1332`) |
| `beta` | 0.0 | 0.04 | With a PEFT model there is no separate reference model; the adapter is disabled to get reference log-probs |
| `temperature` | 1.0 | 1.0 | |
| `top_p`, `top_k` | 1.0, 0 | keep | No filtering, so samples come from the model's own distribution |
| `max_completion_length` | 512 | 64 | |
| `loss_type` | `dapo` | not decided | Plain `grpo` normalizes per sequence, and the docs warn of length bias |
| `scale_rewards` | `group` | `group` | Matches the plan's (r - mean) / std |
| `use_vllm` | False | False | Generation uses HF `generate` |

**8 prompts x 16 generations means 128 completions per step**, so `per_device_train_batch_size` and
`gradient_accumulation_steps` must multiply to 128 (for example 16 x 8).

## vLLM on this machine
Set `VLLM_USE_FLASHINFER_SAMPLER=0` (done in `VLLMSampler`). Triton's driver needs a C compiler once: it is already built in
`~/.triton/cache`. To rebuild after a Triton upgrade, see "Rebuilding the Triton driver" in `docs/research/fast_generation.md`.

Each venv's Triton needs that driver built once. `.venv-eval` used a throwaway compiler in `.cache/zig` (git-ignored):
`CC=$PWD/.cache/zig/zcc .venv-eval/bin/python -c "from triton.backends.nvidia.driver import CudaUtils; CudaUtils()"`.
vLLM cannot start on Qwen3-4B under WSL ("Failed to create GPU mapping"), so 4B samples through HF.
