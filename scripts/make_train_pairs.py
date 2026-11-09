"""Training pairs for the trained methods, per base model. No GPU (reads base-model runs on the TRAIN split).

SFT pairs: every famous-event TRAIN pair, plus TAQA TRAIN pairs whose year-Y ("as-of") answer the base model already states
under at least one of the "As of" / strict / persona prompts (known-only filter: no unknown facts are taught).
DPO pairs (year-swapped, the main DPO variant): for one question and every two kept training years Y1 < Y2 with answers A
(at Y1) and B (at Y2), where B is new after Y1 and A is no longer valid at Y2: at Y1 prefer A over B, at Y2 prefer B over A.
The model can only satisfy both by reading the date. Held-out cutoff years (2015, 2020) never appear.
Usage: uv run python scripts/make_train_pairs.py CONFIG -> data/lookahead/trainpairs_<tag>.json
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "defaults"))

from common import finish_run, start_run
from lookahead import HELDOUT_YEARS, TRAIN_YEARS, _contains, classify, key


def rows(split: str) -> list[dict]:
    with gzip.open(ROOT / "data" / "lookahead" / f"{split}.jsonl.gz", "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def known_pairs(runs: list[str], data: dict) -> set[tuple[int, int]]:
    """(id, year) pairs whose year-Y answer the base model gave under any of the runs' prompts."""
    known = set()
    for run in runs:
        with gzip.open(ROOT / run / "outputs.jsonl.gz", "rt", encoding="utf-8") as f:
            for o in map(json.loads, f):
                if o["year"] is None or o.get("recent"):
                    continue
                rec = data[o["id"]]["cutoffs"][str(o["year"])]
                if classify(o["output"], rec, question=data[o["id"]]["question"])["label"] == "pre":
                    known.add((o["id"], o["year"]))
    return known


def same(a: str, b: str) -> bool:
    ka, kb = key(a), key(b)
    return ka == kb or _contains(ka, kb) or _contains(kb, ka)


def swapped(row: dict, years: list[int]) -> list[dict]:
    out, cut = [], row["cutoffs"]
    for i, y1 in enumerate(years):
        a = cut[str(y1)]["pre_answer"][0]
        for y2 in years[i + 1:]:
            b = cut[str(y2)]["pre_answer"][0]
            if same(a, b) or not any(same(b, p) for p in cut[str(y1)]["post_new"]) or any(same(a, p) for p in cut[str(y2)]["pre_answer"]):
                continue
            out += [{"question": row["question"], "year": y1, "chosen": a, "rejected": b, "kind": "earlier"},
                    {"question": row["question"], "year": y2, "chosen": b, "rejected": a, "kind": "later"}]
            # Every valid later year, not just the nearest: with known-only data, nearest-only gave ~1,000 pairs, 30 DPO steps
            # and a reward margin of ~0 (no learning) on Qwen3-4B and Qwen3-8B.
    return out


def main() -> None:
    cfg, run_dir = start_run(sys.argv[1])
    sft, dpo, stats = [], [], {}
    for split, src in (("famous_train", "famous"), ("train", "taqa")):
        data = {r["id"]: r for r in rows(split)}
        known = known_pairs(cfg["known_runs"], data) if src == "taqa" else None
        n_all = 0
        for r in data.values():
            years = sorted(int(y) for y, rec in r["cutoffs"].items() if rec["post_new"] and int(y) not in HELDOUT_YEARS
                           and (src == "famous" or int(y) in TRAIN_YEARS))
            n_all += len(years)
            if known is not None:
                years = [y for y in years if (r["id"], y) in known]
            sft += [{"question": r["question"], "year": y, "answer": r["cutoffs"][str(y)]["pre_answer"][0], "source": src} for y in years]
            dpo += [{**p, "source": src} for p in swapped(r, years)]
        stats[src] = {"candidate_pairs": n_all, "sft_pairs": sum(p["source"] == src for p in sft), "dpo_pairs": sum(p["source"] == src for p in dpo)}
    assert not any(p["year"] in HELDOUT_YEARS for p in sft + dpo)
    out = ROOT / "data" / "lookahead" / f"trainpairs_{cfg['tag']}.json"
    out.write_text(json.dumps({"sft": sft, "dpo": dpo, "stats": stats}, ensure_ascii=False))
    finish_run(run_dir, stats=stats)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
