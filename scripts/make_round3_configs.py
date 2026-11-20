"""Write every config for the explicit-leak grid, per model, from these tables.

Per (model, method): famous-events test and TAQA test eval set (389 known + 1,500 random questions), both with the
recent-date control (famous: December 2024, TAQA: December 2023), and guardrails (TriviaQA, NQ-Open, SimpleQA, 1,000 each).
Per trained model: known-filter runs on the TAQA train split (As of / strict / persona prompts, train years only), a pairs
config (scripts/make_train_pairs.py) and SFT + replay and year-swapped DPO training configs (scripts/train_explicit.py).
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
    # Large 4-bit checkpoints run through a local `vllm serve` (backend "server"); their load is unreliable here (Project_context/07).
    "q38": {"model": "RedHatAI/Qwen3.8-27B-INT4", "revision": "91bd022d", "backend": "server",
            "serve_flags": ["--revision", "91bd022d", "--language-model-only", "--dtype", "bfloat16", "--max-model-len", "4096", "--max-num-seqs", "8",
                            "--max-num-batched-tokens", "2048", "--gpu-memory-utilization", "0.92", "--enforce-eager"]},
    "g4": {"model": "Intel/gemma-4-31B-it-int4-AutoRound", "revision": "a428c96a", "backend": "server",
           "serve_flags": ["--revision", "a428c96a", "--language-model-only", "--dtype", "bfloat16", "--max-model-len", "4096", "--max-num-seqs", "4",
                           "--max-num-batched-tokens", "2048", "--gpu-memory-utilization", "0.92", "--enforce-eager"]},
    # QLoRA target: the bf16 checkpoint loaded in 4-bit NF4 through HF (vLLM's 4-bit load is unreliable here; Project_context/07).
    # Slow through HF, so: TAQA only on the known test questions, and the known-only filter only on TAQA train questions that
    # Qwen3-8B already knows (data/lookahead/kf_candidates_q38hf.json, written by scripts/make_kf_candidates.py).
    "q38hf": {"model": "Qwen/Qwen3.8-27B", "backend": "hf", "load_in_4bit": True, "sample_dtype": "bfloat16", "sample_batch": 8,
              "taqa_ids_key": "known", "kf_ids_file": "data/lookahead/kf_candidates_q38hf.json"},
}
# Inference-only methods: they work on every model, including 4-bit ones served by vLLM.
METHODS = {
    "base": {"prompt": "asof"},
    "strict": {"prompt": "strict"},
    "fewshot": {"prompt": "asof", "shots_file": "data/lookahead/temporal_shots.json"},
    # Kept as negative results: multi-step prompting that did not help on Qwen3-8B before design v2.
    "selfcheck": {"prompt": "asof", "two_pass": True},
    "timeline": {"prompt": "timeline", "max_tokens": 256},
}
GUARD = {"asof": "asof", "strict": "strict", "persona": "persona", "timeline": "timeline"}
# Trained methods (LoRA adapters from scripts/train_explicit.py; GRPO from scripts/train_grpo.py) run on HF; only for the models they were trained on.
TRAINED = {"q4", "q8", "q38hf"}  # models that get SFT + replay and year-swapped DPO (adapters in results/lookahead_r3_train_<m>_<method>)
RECENT = {"famous_test": 2024, "test": 2023}
SEEDS = {"q4": [0, 1, 2], "q8": [0, 1, 2]}  # training seeds per model (decoding is greedy, so evaluation has no seed)  # recent-date control year per split
TRAIN = {  # per-model training settings; everything else is shared
    "q4": {"sft": {"batch_size": 8, "grad_accum": 4, "lr": 1e-4, "n_replay": 2000}, "dpo": {"batch_size": 8, "grad_accum": 4, "lr": 2e-5},
           # RLVR pilot (scripts/train_grpo.py): batch_size counts sampled answers, so a step = 16 * 4 / 8 = 8 prompts.
           # lr 5e-5: at 1e-5 the policy barely moved (KL ~0.02; results/lookahead_grpo_lr1e5_pilot/README.md).
           "grpo": {"batch_size": 16, "grad_accum": 4, "lr": 5e-5, "num_generations": 8, "temperature": 1.0, "max_completion_length": 32,
                    "beta": 0.04}},
    "q8": {"sft": {"batch_size": 8, "grad_accum": 4, "lr": 1e-4, "n_replay": 2000}, "dpo": {"batch_size": 8, "grad_accum": 4, "lr": 2e-5}},
    "q38hf": {"sft": {"batch_size": 2, "grad_accum": 16, "lr": 1e-4, "n_replay": 500, "load_in_4bit": True},
              "dpo": {"batch_size": 1, "grad_accum": 8, "lr": 2e-5, "load_in_4bit": True, "max_pairs": 1600}},  # ~200 steps; time cap
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    names = []
    for m in sys.argv[1:]:
        plain = f"r3_{m}_plain_guard"  # reference for every method's guardrail change
        (OUT / f"{plain}.yaml").write_text(yaml.safe_dump({"run_id": f"lookahead_{plain}", "seed": 0, "max_tokens": 32, "sample_batch": 64,
                                                          **MODELS[m], "guard_prompt": "plain", "year": 2018, "n": 1000}, sort_keys=False))
        names.append(plain)
        methods = dict(METHODS)
        if m in TRAINED:
            known_runs = []
            for style in ("asof", "strict", "persona"):  # known-only filter: does the base model state the year-Y answer?
                name = f"kf_{m}_{style}"
                (OUT / f"{name}.yaml").write_text(yaml.safe_dump({"run_id": f"lookahead_{name}", "seed": 0, "max_tokens": 32, "sample_batch": 64,
                    **MODELS[m], "prompt": style, "split": "train", "years": [2014, 2016, 2018], "undated": False,
                    **({"ids_file": MODELS[m]["kf_ids_file"]} if MODELS[m].get("kf_ids_file") else {})}, sort_keys=False))
                known_runs.append(f"results/lookahead_{name}")
                names.append(name)
            (OUT / f"pairs_{m}.yaml").write_text(yaml.safe_dump({"run_id": f"lookahead_pairs_{m}", "seed": 0, "tag": m, "known_runs": known_runs}, sort_keys=False))
            for meth in [k for k in ("sft", "dpo", "grpo") if k in TRAIN[m]]:  # GRPO only where configured (q4)
                for seed in SEEDS.get(m, [0]):  # seed 0 keeps the plain names; extra seeds get a _s<seed> suffix
                    name = meth if seed == 0 else f"{meth}_s{seed}"
                    (OUT / f"train_{m}_{name}.yaml").write_text(yaml.safe_dump({"run_id": f"lookahead_r3_train_{m}_{name}", "model": MODELS[m]["model"],
                        "seed": seed, "method": meth, "pairs_file": f"data/lookahead/trainpairs_{m}.json", "lora_r": 16, "epochs": 1,
                        **({"beta": 0.1, "sft_weight": 0.2} if meth == "dpo" else {}), **TRAIN[m][meth]}, sort_keys=False))
                    methods[name] = {"prompt": "asof", "adapter": f"results/lookahead_r3_train_{m}_{name}/adapter", "backend": "hf",
                                     "sample_dtype": "bfloat16", **({"load_in_4bit": True} if MODELS[m].get("load_in_4bit") else {})}
        for meth, spec in methods.items():
            common = {"seed": 0, "max_tokens": 32, "sample_batch": 64, **MODELS[m], **spec}  # spec may raise max_tokens
            base_famous, base_taqa = f"results/lookahead_r3_{m}_base_famous", f"results/lookahead_r3_{m}_base_taqa"
            runs = {
                f"r3_{m}_{meth}_famous": {**common, "split": "famous_test", "known_from": base_famous, "recent_year": RECENT["famous_test"]},
                f"r3_{m}_{meth}_taqa": {**common, "split": "test", "ids_file": "data/lookahead/eval_ids_test.json", "known_from": base_taqa,
                                        "recent_year": RECENT["test"], **({"ids_key": MODELS[m]["taqa_ids_key"]} if MODELS[m].get("taqa_ids_key") else {})},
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
