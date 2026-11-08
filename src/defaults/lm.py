"""Model loading, chat prompts, answer log-probs and generation backends."""
from __future__ import annotations

from pathlib import Path

import torch


# -- prompts -------------------------------------------------------------------
def chat_text(tok, user: str, shots: list[tuple[str, str]] | None = None, system: str | None = None) -> str:
    """Chat prompt ending at the assistant turn, non-thinking. `shots` are earlier (user, assistant) turns."""
    turns = [{"role": "system", "content": system}] if system else []
    turns += [m for u, a in (shots or []) for m in ({"role": "user", "content": u}, {"role": "assistant", "content": a})]
    return tok.apply_chat_template(
        turns + [{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


# -- models --------------------------------------------------------------------
def load_model(name: str, adapter: str | None = None, trainable: bool = False, dtype=torch.bfloat16):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, device_map={"": 0})
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
    if not trainable:
        model.eval()
    return model, tok


def merge_to_disk(name: str, adapter: str, out_dir: Path) -> str:
    """Write base + LoRA as a plain model so that vLLM samples exactly what was trained."""
    # fp32: weights sit on the bf16 grid, so a bf16 merge rounds away most of a small LoRA delta (docs/research/code_review.md).
    model, tok = load_model(name, adapter, dtype=torch.float32)
    merged = model.merge_and_unload()
    merged.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    del model, merged
    free_gpu()
    return str(out_dir)


def free_gpu() -> None:
    import gc

    gc.collect()
    torch.cuda.empty_cache()


# -- sampling ------------------------------------------------------------------
class VLLMSampler:
    """About 25x faster than HF generate here. See docs/research/fast_generation.md."""

    def __init__(self, model_path: str, seed: int = 0, gpu_fraction: float = 0.5, dtype: str = "float16", enforce_eager: bool = False,
                 **llm_kwargs):
        import os

        os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"  # FlashInfer's JIT needs nvcc and ninja; vLLM's own sampler does not.
        from vllm import LLM

        # generation_config="vllm" stops Qwen's stored top_k/top_p/temperature from applying silently.
        # fp16 matched exact fp32 probabilities in the agent's test (N=105k); bf16 did not (p about 1e-12).
        self.llm = LLM(model=model_path, dtype=dtype, gpu_memory_utilization=gpu_fraction, max_model_len=2048,
                       seed=seed, generation_config="vllm", enable_prefix_caching=True,
                       enforce_eager=enforce_eager, **llm_kwargs)  # eager skips CUDA graph capture, which fails on Qwen3-4B under WSL

    def sample(self, prompts: list[str], n: int, temperature: float, max_tokens: int, stop: list[str] | None) -> list[list[str]]:
        from vllm import SamplingParams

        params = SamplingParams(n=n, temperature=temperature, top_p=1.0, top_k=0, repetition_penalty=1.0,
                                max_tokens=max_tokens, stop=stop, include_stop_str_in_output=True)
        outs = self.llm.generate(prompts, params, use_tqdm=False)
        return [[o.text for o in out.outputs] for out in outs]


class HFGreedy:
    """Batched greedy decoding across different prompts, for models vLLM cannot start here. Same call as the samplers."""

    def __init__(self, model, tok, batch_size: int = 64):
        self.model, self.tok, self.batch_size = model, tok, batch_size

    @torch.no_grad()
    def sample(self, prompts: list[str], n: int, temperature: float, max_tokens: int, stop: list[str] | None) -> list[list[str]]:
        if n != 1 or temperature != 0 or stop:
            raise ValueError("HFGreedy does greedy decoding of one output per prompt")
        self.tok.padding_side = "left"
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        out: list[list[str]] = [[] for _ in prompts]
        for start in range(0, len(order), self.batch_size):
            idx = order[start:start + self.batch_size]
            ids = self.tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
            gen = self.model.generate(**ids, do_sample=False, temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
                                      max_new_tokens=max_tokens, pad_token_id=self.tok.pad_token_id)
            for i, text in zip(idx, self.tok.batch_decode(gen[:, ids.input_ids.shape[1]:], skip_special_tokens=True)):
                out[i] = [text]
        return out
