"""M1 steering vectors and M2 learned <as-of-Y> tokens, as forward hooks on a frozen HF model, plus answer log-probs."""
from __future__ import annotations

import torch


def _base(model):
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def decoder_layers(model):
    return _base(model).model.layers


class Steering:
    """Adds alpha * mean residual norm * unit(vector) to the output of decoder layer `layer`, at every position."""

    def __init__(self, model, vectors: dict, layer: int, alpha: float):
        v = vectors["diff"][layer]
        self.add = (alpha * vectors["norm"][layer] * v / v.norm()).to(next(model.parameters()).device)
        self.handle = decoder_layers(model)[layer - 1].register_forward_hook(self._hook)  # layer L = output of block L-1

    def _hook(self, module, inputs, output):
        if isinstance(output, tuple):
            return (output[0] + self.add.to(output[0].dtype),) + tuple(output[1:])
        return output + self.add.to(output.dtype)

    def remove(self) -> None:
        self.handle.remove()


def token_name(year: int) -> str:
    return f"<as-of-{year}>"


class AsOfTokens(torch.nn.Module):
    """One trainable fp32 vector per year. The tokens use spare embedding rows past the tokenizer's vocabulary, and a hook
    on the input embedding swaps in the vectors, so every model weight (and the tied output head) stays untouched."""

    def __init__(self, model, tok, years: list[int], init: torch.Tensor | None = None):
        super().__init__()
        self.years = list(years)
        tok.add_tokens([token_name(y) for y in self.years], special_tokens=True)
        emb = _base(model).get_input_embeddings()
        ids = tok.convert_tokens_to_ids([token_name(y) for y in self.years])
        if max(ids) >= emb.num_embeddings:
            raise ValueError("no spare embedding rows for the new tokens")
        self.register_buffer("lut", torch.full((emb.num_embeddings,), -1, dtype=torch.long, device=emb.weight.device))
        self.lut[torch.tensor(ids, device=emb.weight.device)] = torch.arange(len(ids), device=emb.weight.device)
        if init is None:
            init = torch.stack([self.phrase_embedding(model, tok, f"As of December {y},") for y in self.years])
        self.vectors = torch.nn.Parameter(init.float().to(emb.weight.device).clone())
        self.handle = emb.register_forward_hook(self._hook)

    @staticmethod
    def phrase_embedding(model, tok, text: str) -> torch.Tensor:
        emb = _base(model).get_input_embeddings()
        ids = torch.tensor(tok(text, add_special_tokens=False).input_ids, device=emb.weight.device)
        return emb.weight[ids].float().mean(0).detach()

    def _hook(self, module, inputs, output):
        k = self.lut[inputs[0]]
        sel = k >= 0
        if not sel.any():
            return output
        rep = self.vectors[k.clamp(min=0)].to(output.dtype)
        return torch.where(sel[..., None], rep, output)

    def save(self, path) -> None:
        torch.save({"years": self.years, "vectors": self.vectors.detach().cpu()}, path)

    @classmethod
    def load(cls, model, tok, path, extra_years: dict[int, str] | None = None) -> "AsOfTokens":
        """extra_years: {2015: "interp"} adds a token at the mean of the two neighbouring trained years."""
        saved = torch.load(path)
        years, vecs = list(saved["years"]), saved["vectors"]
        for y, how in (extra_years or {}).items():
            if how != "interp":
                raise ValueError(how)
            lo, hi = max(t for t in saved["years"] if t < y), min(t for t in saved["years"] if t > y)
            w = (y - lo) / (hi - lo)
            vecs = torch.cat([vecs, ((1 - w) * vecs[saved["years"].index(lo)] + w * vecs[saved["years"].index(hi)])[None]])
            years.append(y)
        out = cls(model, tok, years, init=vecs)
        out.requires_grad_(False)
        return out

    def remove(self) -> None:
        self.handle.remove()


def nearest_year(year: int, trained: list[int]) -> int:
    """Nearest trained year; ties go to the earlier year, which cannot leak the later one."""
    return min(trained, key=lambda t: (abs(t - year), t))


def answer_logprobs(model, tok, prompts: list[str], answers: list[str], grad: bool = False, batch_size: int = 32) -> torch.Tensor:
    """Sum of log p(answer tokens, then end of turn | chat prompt). Prompts are full chat texts ending at the assistant turn."""
    base = _base(model)
    device = next(base.parameters()).device
    end = tok.convert_tokens_to_ids("<|im_end|>")
    p_ids = [tok(p, add_special_tokens=False).input_ids for p in prompts]
    a_ids = [tok(a, add_special_tokens=False).input_ids + [end] for a in answers]
    out = []
    with torch.set_grad_enabled(grad):
        for s in range(0, len(prompts), batch_size):
            seqs = [p + a for p, a in zip(p_ids[s:s + batch_size], a_ids[s:s + batch_size])]
            width = max(map(len, seqs))
            ids = torch.tensor([q + [tok.pad_token_id] * (width - len(q)) for q in seqs], device=device)
            mask = torch.tensor([[1] * len(q) + [0] * (width - len(q)) for q in seqs], device=device)
            hidden = base.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
            rows, cols, tgt, owner = [], [], [], []
            for r, (p, a) in enumerate(zip(p_ids[s:s + batch_size], a_ids[s:s + batch_size])):
                rows += [r] * len(a)
                cols += list(range(len(p) - 1, len(p) + len(a) - 1))
                tgt += a
                owner += [r] * len(a)
            logp = base.lm_head(hidden[rows, cols]).float().log_softmax(-1)
            tok_lp = logp.gather(1, torch.tensor(tgt, device=device)[:, None]).squeeze(1)
            out.append(torch.zeros(len(seqs), device=device).index_add(0, torch.tensor(owner, device=device), tok_lp))
    return torch.cat(out)
