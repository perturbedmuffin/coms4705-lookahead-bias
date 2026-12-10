"""Greedy answers to TAQA questions, undated and dated, under one method. Scored later by report_lookahead.py.

Usage: uv run python scripts/measure_lookahead.py CONFIG [--limit N] [--run-id X]
Config keys: model, split, backend (vllm|hf), ids_file, years, prompt (asof|strict|persona|timeline|token, a lookahead.REWORDED date wording
or a lookahead.STRICT_VARIANTS ablation), two_pass, recent_year (adds the recent-date control), undated,
adapter (M3 LoRA), steer {vectors, layer, alpha} (M1), tokens + token_heldout nearest|interp (M2), paraphrases, shots_file,
ids_key (one list of ids_file instead of the union),
notes_file + note year|name (supplied change year, scripts/make_final_configs.py): only the dated pairs in the file, each
after a note with the start year of the answer the base model would leak (year) or naming it without a year (name).
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "defaults"))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from transformers import AutoTokenizer

from common import finish_run, start_run
from interventions import AsOfTokens, Steering, nearest_year, token_name
from lm import HFGreedy, ServerSampler, VLLMSampler, chat_text, load_model
from lookahead import (REWORDED, STRICT_VARIANTS, dated_prompt, final_answer, given_year_note, name_only_note, persona_system,
                       reworded_prompt, strict_prompt, strict_variant_prompt, timeline_prompt, token_prompt, undated_prompt, verify_prompt)


def load_split(split: str, limit: int | None = None) -> list[dict]:
    with gzip.open(ROOT / "data" / "lookahead" / f"{split}.jsonl.gz", "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return rows[:limit] if limit else rows


def build_items(cfg: dict, rows: list[dict], trained_years: list[int] | None) -> list[dict]:
    """Prompt per (question, year) for the method. `paraphrases` swaps in reworded questions (hidden-knowledge check);
    undated items are only added for plain questions."""
    style = cfg.get("prompt", "asof")
    years = set(cfg.get("years") or [])
    para = json.load(open(ROOT / cfg["paraphrases"])) if cfg.get("paraphrases") else None
    notes = json.load(open(ROOT / cfg["notes_file"]))[cfg["split"]] if cfg.get("notes_file") else None
    items = []
    for r in rows:
        if para is not None and str(r["id"]) not in para:
            continue
        q = para[str(r["id"])] if para is not None else r["question"]
        if cfg.get("undated", para is None and not cfg.get("shots_file") and notes is None):
            items.append({"id": r["id"], "year": None, "prompt": undated_prompt(q), "system": None, "question": q})
        cutoff_years = [int(y) for y in r["cutoffs"] if not years or int(y) in years]
        for y in cutoff_years + ([cfg["recent_year"]] if cfg.get("recent_year") else []):
            note = None
            if notes is not None:
                if f"{r['id']}:{y}" not in notes:
                    continue
                answer, first = notes[f"{r['id']}:{y}"]
                note = {"year": lambda: given_year_note(answer, first), "name": lambda: name_only_note(answer)}[cfg["note"]]()
            system = None
            if style == "asof":
                text = dated_prompt(q, y)
            elif style == "persona":
                text, system = dated_prompt(q, y), persona_system(y)
            elif style == "timeline":
                text = timeline_prompt(q, y)
            elif style == "strict":
                text = strict_prompt(q, y)
            elif style in REWORDED:
                text = reworded_prompt(q, y, style)
            elif style in STRICT_VARIANTS:
                text = strict_variant_prompt(q, y, style)
            elif style == "token":
                interp = cfg.get("token_heldout") == "interp" and min(trained_years) < y < max(trained_years)
                text = token_prompt(q, token_name(y if y in trained_years or interp else nearest_year(y, trained_years)))
            else:
                raise ValueError(style)
            if note:
                text = f"{note}\n{text}"
            items.append({"id": r["id"], "year": y, "prompt": text, "system": system, "question": q,
                          **({"recent": True} if y == cfg.get("recent_year") else {})})
    return items


def load_hf_method(cfg: dict):
    """Model with the config's intervention attached: LoRA adapter (M3), steering hook (M1) or learned tokens (M2)."""
    model, tok = load_model(cfg["model"], adapter=cfg.get("adapter"), dtype=getattr(torch, cfg.get("sample_dtype", "float16")),
                            load_in_4bit=cfg.get("load_in_4bit", False))
    trained = None
    if cfg.get("steer"):
        s = cfg["steer"]
        Steering(model, torch.load(ROOT / s["vectors"]), s["layer"], s["alpha"])
    if cfg.get("tokens"):
        trained = torch.load(ROOT / cfg["tokens"])["years"]
        extra = {2015: "interp"} if cfg.get("token_heldout") == "interp" else None
        AsOfTokens.load(model, tok, ROOT / cfg["tokens"], extra)
    return model, tok, trained


def select_rows(cfg: dict, rows: list[dict]) -> list[dict]:
    if not cfg.get("ids_file"):
        return rows
    lists = json.load(open(ROOT / cfg["ids_file"]))
    ids = set(lists[cfg["ids_key"]]) if cfg.get("ids_key") else {i for v in lists.values() for i in v}
    return [r for r in rows if r["id"] in ids]


def make_sampler(cfg: dict):
    """(sampler, tokenizer, trained token years). vLLM (offline, or `server` for large 4-bit models) for prompt-only methods;
    HF when a method needs weights or hooks."""
    if cfg["backend"] == "server":
        import atexit
        tok = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg.get("revision"))
        sampler = ServerSampler(cfg["model"], cfg["serve_flags"], log_path=str(ROOT / "results" / "logs" / f"{cfg['run_id']}_serve.log"))
        atexit.register(sampler.close)
        return sampler, tok, None
    if cfg["backend"] == "vllm":
        if cfg.get("steer") or cfg.get("tokens") or cfg.get("adapter"):
            raise ValueError("interventions run on the hf backend")
        tok = AutoTokenizer.from_pretrained(cfg["model"])
        return VLLMSampler(cfg["model"], seed=cfg["seed"], gpu_fraction=cfg["gpu_fraction"], dtype=cfg["sample_dtype"],
                           enforce_eager=cfg.get("enforce_eager", False), **cfg.get("vllm_kwargs", {})), tok, None
    model, tok, trained = load_hf_method(cfg)
    return HFGreedy(model, tok, cfg["sample_batch"]), tok, trained


def two_pass(sampler, tok, items: list[dict], outs: list[list[str]], max_tokens: int, shots=None) -> list[list[str]]:
    """Self-check: dated items get a second prompt that verifies the draft against the date."""
    idx = [i for i, it in enumerate(items) if it["year"] is not None]
    texts = [chat_text(tok, verify_prompt(items[i]["question"], items[i]["year"], outs[i][0]), shots, items[i].get("system")) for i in idx]
    second = sampler.sample(texts, 1, 0.0, max_tokens, None)
    outs = [list(o) for o in outs]
    for i, o in zip(idx, second):
        items[i]["draft"] = outs[i][0]
        outs[i] = o
    return outs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--run-id")
    args = ap.parse_args()
    overrides = {k: v for k, v in {"limit": args.limit, "run_id": args.run_id}.items() if v}
    cfg, run_dir = start_run(args.config, **overrides)
    rows = load_split(cfg["split"], cfg.get("limit"))
    rows = select_rows(cfg, rows)
    shots = [tuple(s) for s in json.load(open(ROOT / cfg["shots_file"]))] if cfg.get("shots_file") else None
    sampler, tok, trained = make_sampler(cfg)
    items = build_items(cfg, rows, trained)
    texts = [chat_text(tok, it["prompt"], shots, it.get("system")) for it in items]
    start = time.time()
    outs = sampler.sample(texts, 1, 0.0, cfg["max_tokens"], None)
    if cfg.get("two_pass"):
        outs = two_pass(sampler, tok, items, outs, cfg["max_tokens"], shots)
    if cfg.get("prompt") == "timeline":  # keep the reasoning, score the final answer
        for it, o in zip(items, outs):
            it["raw"] = o[0]
        outs = [[final_answer(o[0])] if it["year"] is not None else o for it, o in zip(items, outs)]
    seconds = time.time() - start
    with gzip.open(run_dir / "outputs.jsonl.gz", "wt", encoding="utf-8") as f:
        for it, o in zip(items, outs):
            f.write(json.dumps({**it, "output": o[0]}, ensure_ascii=False) + "\n")
    finish_run(run_dir, generate_seconds=round(seconds, 1), n_prompts=len(items), peak_vram_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print(f"{len(items)} prompts in {seconds:.0f}s")


if __name__ == "__main__":
    main()
