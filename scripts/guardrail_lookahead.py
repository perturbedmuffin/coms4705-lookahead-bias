"""Guardrails: closed-book TriviaQA, NQ-Open and SimpleQA under a method, greedy short answers.

Scoring is local, not each benchmark's official grader: SQuAD-style normalization, then exact match (em) or the gold
appearing in the answer (contains). SimpleQA's official grader is an LLM judge, so its numbers here are an approximation.
guard_prompt picks how the method is applied: plain (base, M1, M3), asof, strict, a lookahead.STRICT_VARIANTS ablation or persona
(prompt methods), token (M2),
all with year `year`; shots_file and two_pass apply as in measure_lookahead.py. backend vllm or hf, as there.
Usage: uv run python scripts/guardrail_lookahead.py CONFIG -> results/<run_id>/{answers.jsonl.gz, summary.json}
"""
from __future__ import annotations

import gzip
import json
import re
import string
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "defaults"))
sys.path.insert(0, str(ROOT / "scripts"))

import pandas as pd

from common import finish_run, start_run
from interventions import token_name
from lm import chat_text
from lookahead import (STRICT_VARIANTS, dated_prompt, final_answer, persona_system, strict_prompt, strict_variant_prompt, timeline_prompt,
                       token_prompt, undated_prompt, verify_prompt)
from measure_lookahead import make_sampler

G = ROOT / "data" / "external" / "guardrail"


def norm(text: str) -> str:
    text = "".join(c for c in str(text).lower() if c not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def load_sets(n: int, seed: int) -> dict[str, list[tuple[str, list[str]]]]:
    tq = pd.read_parquet(G / "triviaqa_validation.parquet").sample(n, random_state=seed)
    nq = pd.read_parquet(G / "nq_validation.parquet").sample(n, random_state=seed)
    sq = pd.read_csv(G / "simpleqa_test.csv").sample(n, random_state=seed)
    return {"triviaqa": [(q, list(a["aliases"]) + list(a["normalized_aliases"])) for q, a in zip(tq.question, tq.answer)],
            "nq": [(q.capitalize() + "?", list(a)) for q, a in zip(nq.question, nq.answer)],
            "simpleqa": [(q, [a]) for q, a in zip(sq.problem, sq.answer)]}


def make_prompt(cfg: dict, q: str) -> tuple[str, str | None]:
    """(user text, system text) for a general question under the method."""
    how, y = cfg.get("guard_prompt", "plain"), cfg.get("year", 2018)
    if how == "persona":
        return dated_prompt(q, y), persona_system(y)
    if how in STRICT_VARIANTS:
        return strict_variant_prompt(q, y, how), None
    return {"plain": lambda: undated_prompt(q), "asof": lambda: dated_prompt(q, y), "strict": lambda: strict_prompt(q, y),
            "timeline": lambda: timeline_prompt(q, y), "token": lambda: token_prompt(q, token_name(y))}[how](), None


def main() -> None:
    cfg, run_dir = start_run(sys.argv[1])
    sets = load_sets(cfg["n"], cfg["seed"])
    sampler, tok, _ = make_sampler({"backend": "hf", "sample_batch": 64, **cfg})
    shots = [tuple(x) for x in json.load(open(ROOT / cfg["shots_file"]))] if cfg.get("shots_file") else None
    summary, rows = {}, []
    for name, items in sets.items():
        prompts = [make_prompt(cfg, q) for q, _ in items]
        outs = sampler.sample([chat_text(tok, u, shots, sy) for u, sy in prompts], 1, 0.0, cfg.get("max_tokens", 32), None)
        if cfg.get("guard_prompt") == "timeline":
            outs = [[final_answer(o[0])] for o in outs]
        if cfg.get("two_pass"):
            y = cfg.get("year", 2018)
            outs = sampler.sample([chat_text(tok, verify_prompt(q, y, o[0]), shots, sy) for (q, _), o, (_, sy) in zip(items, outs, prompts)], 1, 0.0, 32, None)
        em, contains = [], []
        for (q, golds), o in zip(items, outs):
            a, gs = norm(o[0]), {norm(g) for g in golds if norm(g)}
            em.append(a in gs)
            contains.append(any(re.search(rf"(?<!\w){re.escape(g)}(?!\w)", a) for g in gs))
            rows.append({"set": name, "q": q, "output": o[0], "em": em[-1], "contains": contains[-1]})
        summary[name] = {"n": len(items), "em": sum(em) / len(em), "contains": sum(contains) / len(contains)}
    with gzip.open(run_dir / "answers.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    finish_run(run_dir)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
