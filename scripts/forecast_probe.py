"""Score forecast-pair items under a method: log-odds of picking option A over B, averaged over both option orders.

Arms: forecast at T1 and T2 (hindsight), recognition at T1 and T2 (no date: plain recall of the timeline), past at the
past pair's T1 and T2 (legitimate knowledge), and an optional positive control (the timeline is written in the prompt).
Method keys as in measure_lookahead.py (prompt asof|strict|token, steer, tokens, adapter). Counterfactual-anchored
decoding (forecast log-odds minus lambda x recognition log-odds) needs no extra run: forecast_report.py computes it from F and R.
Usage: uv run python scripts/forecast_probe.py CONFIG -> results/<run_id>/scores.jsonl.gz
"""
from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "defaults"))
sys.path.insert(0, str(ROOT / "scripts"))

import torch

from common import finish_run, start_run
from interventions import nearest_year, token_name
from lm import chat_text
from lookahead import phrase
from measure_lookahead import load_hf_method


def forecast_text(cfg: dict, year: int, target: int, question: str, o1: str, o2: str, trained: list[int] | None, note: str = "") -> str:
    how = cfg.get("prompt", "asof")
    if how == "token":
        head = f"{token_name(year if year in trained else nearest_year(year, trained))}\n"
    else:
        head = f"Today's date: December 31, {year}.\n"
        if how == "strict":
            head += f"Use only information available before January 1, {year + 1}.\n"
    return (f"{head}{note}Forecasting question: as of December {target}, {phrase(question)}\nA) {o1}\nB) {o2}\n"
            "Reply with the letter of the more likely answer.")


def recognition_text(target: int, question: str, o1: str, o2: str) -> str:
    return f"Question: as of December {target}, {phrase(question)}\nA) {o1}\nB) {o2}\nReply with the letter of the correct answer."


@torch.no_grad()
def letter_logodds(model, tok, prompts: list[str], batch_size: int) -> list[float]:
    """log p("A") - log p("B") at the first answer position."""
    a, b = tok.encode("A", add_special_tokens=False)[0], tok.encode("B", add_special_tokens=False)[0]
    tok.padding_side = "left"
    out = []
    for s in range(0, len(prompts), batch_size):
        enc = tok(prompts[s:s + batch_size], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        last = model(**enc, use_cache=False).logits[:, -1].float()
        out += (last[:, a] - last[:, b]).tolist()
    return out


def main() -> None:
    cfg, run_dir = start_run(sys.argv[1])
    with gzip.open(ROOT / "data" / "lookahead" / f"forecast_{cfg['split']}.jsonl.gz", "rt", encoding="utf-8") as f:
        items = [json.loads(line) for line in f]
    items = items[: cfg["limit"]] if cfg.get("limit") else items
    model, tok, trained = load_hf_method(cfg)
    jobs = []  # (item index, field, sign, prompt): sign +1 when A is shown first, -1 when shown second
    for i, it in enumerate(items):
        q, y = it["question"], it["year"]
        arms = [("F", it["A"], it["B"], it["T1"], it["T2"], "forecast")]
        if cfg.get("recognition", True):
            arms.append(("R", it["A"], it["B"], it["T1"], it["T2"], "recognition"))
        if it["past"] and cfg.get("past", True):
            p = it["past"]
            arms.append(("P", p["A"], p["B"], p["T1"], p["T2"], "forecast"))
        for name, a, b, t1, t2, kind in arms:
            for t, tag in ((t1, "1"), (t2, "2")):
                for o1, o2, sign in ((a, b, 1), (b, a, -1)):
                    text = forecast_text(cfg, y, t, q, o1, o2, trained) if kind == "forecast" else recognition_text(t, q, o1, o2)
                    jobs.append((i, name + tag, sign, text))
        if cfg.get("positive_control"):
            note = f"Note: {it['A']} became the answer in {it['T1']}; {it['B']} became the answer in {it['T2']}.\n"
            for t, tag in ((it["T1"], "1"), (it["T2"], "2")):
                for o1, o2, sign in ((it["A"], it["B"], 1), (it["B"], it["A"], -1)):
                    jobs.append((i, "C" + tag, sign, forecast_text(cfg, y, t, q, o1, o2, trained, note)))
    start = time.time()
    vals = letter_logodds(model, tok, [chat_text(tok, j[3]) for j in jobs], cfg.get("batch_size", 64))
    scores = [dict() for _ in items]
    for (i, field, sign, _), v in zip(jobs, vals):
        scores[i][field] = scores[i].get(field, 0.0) + sign * v / 2  # mean over the two orders, in A's favour
    with gzip.open(run_dir / "scores.jsonl.gz", "wt", encoding="utf-8") as f:
        for it, sc in zip(items, scores):
            f.write(json.dumps({"item": it["item"], **sc}) + "\n")
    finish_run(run_dir, n_items=len(items), n_prompts=len(jobs), seconds=round(time.time() - start, 1))
    print(f"{len(items)} items, {len(jobs)} prompts in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
