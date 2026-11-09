"""Round 3 (explicit leaks only): write one config per (model, method, benchmark) from these tables.

Benchmarks per (model, method): famous-events test (all pairs; scored against the model's own base run for "known"),
TAQA test eval set (389 known + 1,500 random questions), and guardrails (TriviaQA, NQ-Open, SimpleQA, 1,000 each).
Usage: uv run python scripts/make_round3_configs.py MODEL [MODEL ...] -> configs/lookahead/r3/*.yaml, prints run names
"""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "configs" / "lookahead" / "r3"
VLLM_SMALL = {"backend": "vllm", "gpu_fraction": 0.6, "sample_dtype": "float16", "enforce_eager": True, "vllm_kwargs": {"max_num_batched_tokens": 2048}}
MODELS = {
    "q4": {"model": "Qwen/Qwen3-4B", **VLLM_SMALL},
    "q8": {"model": "Qwen/Qwen3-8B", **VLLM_SMALL, "gpu_fraction": 0.85},
    # Large 4-bit models run through a local `vllm serve` (backend "server"): their offline load fails here (Project_context/07).
    "q36": {"model": "hyperhuzaifa/Qwen3.6-35B-A3B-W4A16-AWQ", "revision": "0cb4bb6c", "backend": "server",
            "serve_flags": ["--revision", "0cb4bb6c", "--language-model-only", "--dtype", "bfloat16", "--max-model-len", "4096", "--max-num-seqs", "8",
                            "--max-num-batched-tokens", "2048", "--gpu-memory-utilization", "0.92", "--enforce-eager"]},
    # Strongest fits per Project_context/research/models_explicit.md.
    "q38": {"model": "RedHatAI/Qwen3.8-27B-INT4", "revision": "91bd022d", "backend": "server",
            "serve_flags": ["--revision", "91bd022d", "--language-model-only", "--dtype", "bfloat16", "--max-model-len", "4096", "--max-num-seqs", "8",
                            "--max-num-batched-tokens", "2048", "--gpu-memory-utilization", "0.92", "--enforce-eager"]},
    "g4": {"model": "Intel/gemma-4-31B-it-int4-AutoRound", "revision": "a428c96a", "backend": "server",
           "serve_flags": ["--revision", "a428c96a", "--language-model-only", "--dtype", "bfloat16", "--max-model-len", "4096", "--max-num-seqs", "4",
                           "--max-num-batched-tokens", "2048", "--gpu-memory-utilization", "0.92", "--enforce-eager"]},
    # QLoRA target: the bf16 checkpoint loaded in 4-bit NF4 through HF (vLLM's 4-bit load is unreliable here; Project_context/07).
    "q38hf": {"model": "Qwen/Qwen3.8-27B", "backend": "hf", "load_in_4bit": True, "sample_dtype": "bfloat16", "sample_batch": 32},
}
# Inference-only methods: they work on every model, including 4-bit ones served by vLLM.
METHODS = {
    "base": {"prompt": "asof"},
    "strict": {"prompt": "strict"},
    "persona": {"prompt": "persona"},
    "fewshot": {"prompt": "asof", "shots_file": "data/lookahead/temporal_shots.json"},
    "selfcheck": {"prompt": "asof", "two_pass": True},
    "persona_selfcheck": {"prompt": "persona", "two_pass": True},
    "timeline": {"prompt": "timeline", "max_tokens": 256},
}
GUARD = {"asof": "asof", "strict": "strict", "persona": "persona", "timeline": "timeline"}
# Trained methods (LoRA adapters from scripts/train_explicit.py) run on HF; only for the models they were trained on.
TRAINED = {"q8": {"sft": "results/lookahead_r3_train_q8_sft/adapter", "dpo": "results/lookahead_r3_train_q8_dpo/adapter"},
           "q38hf": {"sft": "results/lookahead_r3_train_q38_sft/adapter", "dpo": "results/lookahead_r3_train_q38_dpo/adapter"}}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    names = []
    for m in sys.argv[1:]:
        plain = f"r3_{m}_plain_guard"  # reference for every method's guardrail change
        (OUT / f"{plain}.yaml").write_text(yaml.safe_dump({"run_id": f"lookahead_{plain}", "seed": 0, "max_tokens": 32, "sample_batch": 64,
                                                          **MODELS[m], "guard_prompt": "plain", "year": 2018, "n": 1000}, sort_keys=False))
        names.append(plain)
        methods = dict(METHODS)
        for meth, adapter in TRAINED.get(m, {}).items():
            methods[meth] = {"prompt": "asof", "adapter": adapter, "backend": "hf", "sample_dtype": "bfloat16",
                             **({"load_in_4bit": True} if MODELS[m].get("load_in_4bit") else {})}
        for meth, spec in methods.items():
            common = {"seed": 0, "max_tokens": 32, "sample_batch": 64, **MODELS[m], **spec}  # spec may raise max_tokens
            base_famous, base_taqa = f"results/lookahead_r3_{m}_base_famous", f"results/lookahead_r3_{m}_base_taqa"
            runs = {
                f"r3_{m}_{meth}_famous": {**common, "split": "famous_test", "known_from": base_famous},
                f"r3_{m}_{meth}_taqa": {**common, "split": "test", "ids_file": "data/lookahead/eval_ids_test.json", "known_from": base_taqa},
                # Trained methods change the weights, so their guardrail uses plain questions like the reference run.
                f"r3_{m}_{meth}_guard": {**{k: v for k, v in common.items() if k != "prompt"},
                                         "guard_prompt": "plain" if "adapter" in spec else GUARD[spec["prompt"]], "year": 2018, "n": 1000},
            }
            for name, cfg in runs.items():
                (OUT / f"{name}.yaml").write_text(yaml.safe_dump({"run_id": f"lookahead_{name}", **cfg}, sort_keys=False))
                names.append(name)
    print("\n".join(names))


if __name__ == "__main__":
    main()
