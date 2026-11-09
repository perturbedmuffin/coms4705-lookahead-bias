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
def quant_4bit(compute_dtype=torch.bfloat16):
    """QLoRA-style 4-bit NF4 weights (bitsandbytes), for models too large for bf16 on one 24 GB GPU."""
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=compute_dtype)


def load_model(name: str, adapter: str | None = None, trainable: bool = False, dtype=torch.bfloat16, load_in_4bit: bool = False):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "right"
    extra = {"quantization_config": quant_4bit(dtype)} if load_in_4bit else {}
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, device_map={"": 0}, **extra)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
    if not trainable:
        model.eval()
    return model, tok


def merge_to_disk(name: str, adapter: str, out_dir: Path) -> str:
    """Write base + LoRA as a plain model so that vLLM samples exactly what was trained."""
    # fp32: weights sit on the bf16 grid, so a bf16 merge rounds away most of a small LoRA delta.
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
def wait_for_idle_gpu(max_used_mib: int = 3000, timeout_s: int = 600) -> None:
    """Block until GPU memory in use is below max_used_mib (other processes finished releasing it), or time out."""
    import subprocess
    import time

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        if used.strip() and int(used.split()[0]) < max_used_mib:
            time.sleep(10)  # let the driver settle after the release
            return
        time.sleep(10)


class ServerSampler:
    """Starts `vllm serve` for the model and sends already chat-formatted prompts to /v1/completions (greedy).
    Large 4-bit models load in server mode on this machine while the offline LLM path fails during the weight repack."""

    def __init__(self, model: str, flags: list[str], port: int = 8041, concurrency: int = 16, log_path: str | None = None,
                 attempts: int = 3):
        import os
        import subprocess
        import time

        import httpx

        env = {**os.environ, "VLLM_USE_FLASHINFER_SAMPLER": "0"}
        self.url, self.concurrency = f"http://127.0.0.1:{port}", concurrency
        cmd = [str(Path(__file__).resolve().parents[2] / ".venv" / "bin" / "vllm"), "serve", model, "--served-model-name", "m",
               "--port", str(port), "--seed", "0", "--generation-config", "vllm", *flags]
        # Under WSL a large load sometimes fails with "CUDA driver error: device not ready", e.g. while the GPU is still
        # releasing a previous process's memory. Wait for an idle GPU and retry.
        for attempt in range(1, attempts + 1):
            wait_for_idle_gpu()
            log = open(f"{log_path}.{attempt}" if log_path else os.devnull, "w")
            self.proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
            for _ in range(240):
                if self.proc.poll() is not None:
                    break
                try:
                    if httpx.get(self.url + "/health", timeout=5).status_code == 200:
                        return
                except httpx.HTTPError:
                    pass
                time.sleep(5)
            self.close()
            time.sleep(60)
        raise RuntimeError(f"vllm serve failed {attempts} times; see {log_path}.*")

    def sample(self, prompts: list[str], n: int, temperature: float, max_tokens: int, stop: list[str] | None) -> list[list[str]]:
        import asyncio

        import httpx

        async def run():
            sem = asyncio.Semaphore(self.concurrency)
            async with httpx.AsyncClient(timeout=600) as client:
                async def one(p):
                    async with sem:
                        r = await client.post(self.url + "/v1/completions", json={"model": "m", "prompt": p, "n": n, "temperature": temperature,
                                                                                 "top_p": 1.0, "max_tokens": max_tokens, "stop": stop,
                                                                                 "add_special_tokens": False})  # the chat template already has them
                        r.raise_for_status()
                        return [c["text"] for c in r.json()["choices"]]
                return await asyncio.gather(*(one(p) for p in prompts))
        return asyncio.run(run())

    def close(self) -> None:
        if getattr(self, "proc", None) is not None and self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait(timeout=120)


class VLLMSampler:
    """About 25x faster than HF generate here. Machine-specific settings: Project_context/07_infrastructure.md."""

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
