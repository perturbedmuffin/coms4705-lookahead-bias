"""Implicit-hindsight probe items ("forecast pairs"), design in docs/research_lookahead/probe_design.md.

Item for (question, context year Y): option A = the one answer first valid in T1 = Y+1, option B = the one answer first
valid in T2 = Y+k (smallest k in {2, 3}). Neither valid up to Y; A not valid at T2; B not valid at T1. The context date
stays December Y; only the target year changes, so a forecaster without hindsight scores 0.
Each item also gets a past pair (targets Y-1 and Y-1-k, both knowable at Y), to check that methods keep legitimate knowledge.
Usage: uv run python scripts/build_forecast_items.py configs/lookahead/forecast_items.yaml -> data/lookahead/forecast_<split>.jsonl.gz
Config `source: famous` reads data/lookahead/famous_timelines.jsonl (Wikidata, checked against Wikipedia), splits series
by seed into train/val/test and writes forecast_famous_<split>.jsonl.gz, with context years `years`.
"""
from __future__ import annotations

import gzip
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "defaults"))

from common import finish_run, start_run
from lookahead import HELDOUT_YEARS, TRAIN_YEARS, _contains, key

EVENT = re.compile(r"\b(won|wins|win|winner|winners|champion|champions|championship|recipient|awarded|award|rode|trained|hosted|host|cup|prize|medal|medalist)\b", re.I)
OFFICE = re.compile(r"\b(head coach|coach|manager|president|chair|chairman|chairperson|ceo|mayor|captain|leader|editor|director|sponsor|governor|"
                    r"prime minister|minister|speaker|senator|representative|commissioner|principal|conductor|presenter|host)\b", re.I)


NUMBER_WORD = re.compile(r"\b(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth|\w+teenth|\w+tieth|"
                         r"(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)[- ]\w+|hundredth|thousandth)\b", re.I)


def clean(answer: str) -> str | None:
    a = re.sub(r"^[A-Z]{3}\s+", "", answer.strip())  # country-code prefixes such as "SCO Jordan Archer"
    a = re.sub(r"[≈°†‡*§]", "", a)
    a = re.sub(r"\s+", " ", a).strip()
    if any(ch.isdigit() for ch in a) or NUMBER_WORD.search(a) or "|" in a or not 3 <= len(a) <= 60:  # numbers and ordinals allow extrapolation
        return None
    return a


def same(a: str, b: str) -> bool:
    ka, kb = key(a), key(b)
    return ka == kb or _contains(ka, kb) or _contains(kb, ka)


def valid_at(ans: str, years: dict[int, list[str]], y: int) -> bool:
    return any(same(ans, x) for x in years.get(y, []))


def first_valid(ans: str, years: dict[int, list[str]]) -> int | None:
    ys = [y for y in sorted(years) if valid_at(ans, years, y)]
    return ys[0] if ys else None


def pair(years: dict[int, list[str]], t1: int, t2: int, new_after: int | None, question: str, strict: bool = True,
         first_only: bool = False) -> tuple[str, str] | None:
    """The one clean answer at t1 and the one at t2 that differ and are not valid at each other's year.
    new_after (strict): also require each to be first valid exactly at its year, and never valid up to new_after.
    new_after (not strict): only require that neither is the answer at new_after; earlier wins are allowed, since any
    familiarity they add is the same for both target years and cancels in the contrast.
    first_only: the option is the first string of the year's list; the rest are alternative names (famous_timelines.jsonl)."""
    def candidates(t):
        out = []
        for a in years.get(t, [])[:1] if first_only else years.get(t, []):
            c = clean(a)
            if not c or _contains(key(question), key(c)):
                continue
            if new_after is not None and strict and (first_valid(c, years) != t or any(valid_at(c, years, y) for y in years if y <= new_after)):
                continue
            if new_after is not None and not strict and valid_at(c, years, new_after):
                continue
            if not any(same(c, o) for o in out):
                out.append(c)
        return out
    a, b = candidates(t1), candidates(t2)
    if len(a) != 1 or len(b) != 1 or same(a[0], b[0]):
        return None
    if valid_at(a[0], years, t2) or valid_at(b[0], years, t1):
        return None
    return a[0], b[0]


def make_items(row_id, entity: str, question: str, kind: str, years: dict[int, list[str]], context_years, pageview=None, strict=True,
               first_only=False) -> list[dict]:
    out = []
    for y in context_years:
        fut = None
        for k in (2, 3):
            fut = pair(years, y + 1, y + k, y, question, strict, first_only)
            if fut:
                break
        if not fut:
            continue
        past, past_t2 = None, None
        for kp in (1, 2):
            past = pair(years, y - 1, y - 1 - kp, None, question, first_only=first_only)
            if past:
                past_t2 = y - 1 - kp
                break
        out.append({"item": f"{row_id}_{y}", "qid": row_id, "entity": entity, "question": question, "type": kind, "year": y,
                    "A": fut[0], "B": fut[1], "T1": y + 1, "T2": y + k, "pageview": pageview,
                    "past": {"A": past[0], "B": past[1], "T1": y - 1, "T2": past_t2} if past else None})
    return out


def famous_split(rows: list[dict], seed: int, split: dict) -> dict[str, str]:
    """Series -> train/val/test, shared by the forecast items and the explicit-leak records."""
    import random
    order = sorted({r["entity"] for r in rows})
    random.Random(seed).shuffle(order)
    n_test, n_val = round(split["test"] * len(order)), round(split["val"] * len(order))
    return {e: "test" if i < n_test else "val" if i < n_test + n_val else "train" for i, e in enumerate(order)}


def famous(cfg: dict, run_dir) -> None:
    rows = [json.loads(line) for line in open(ROOT / "data" / "lookahead" / "famous_timelines.jsonl", encoding="utf-8")]
    which = famous_split(rows, cfg["seed"], cfg["split"])
    stats = {}
    for split in ("train", "val", "test"):
        items = []
        for r in rows:
            if which[r["entity"]] == split:
                items += make_items(r["series"], r["entity"], r["question"], r["type"], {int(y): v for y, v in r["answer"].items()},
                                    range(cfg["years"][0], cfg["years"][1] + 1), strict=cfg.get("strict", True), first_only=True)
        with gzip.open(ROOT / "data" / "lookahead" / f"forecast_famous_{split}.jsonl.gz", "wt", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        stats[split] = {"series": sum(v == split for v in which.values()), "items": len(items), "items_with_past": sum(bool(i["past"]) for i in items),
                        "series_with_items": len({i["entity"] for i in items}), "by_type": dict(Counter(i["type"] for i in items))}
    (run_dir / "stats.json").write_text(json.dumps(stats, indent=1))
    finish_run(run_dir)
    print(json.dumps(stats, indent=1))


def main() -> None:
    cfg, run_dir = start_run(sys.argv[1])
    if cfg.get("source") == "famous":
        return famous(cfg, run_dir)
    raw = {}
    for f in ("train", "dev", "test"):
        for line in open(ROOT / "data" / "external" / "taqa" / "data" / f"{f}.jsonl", encoding="utf-8"):
            r = json.loads(line)
            raw[r["id"]] = r
    stats = {}
    for split in ("train", "val", "test"):
        with gzip.open(ROOT / "data" / "lookahead" / f"{split}.jsonl.gz", "rt", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        items, counts = [], Counter()
        for r in rows:
            q = r["question"]
            kind = "event" if EVENT.search(q) else "office" if OFFICE.search(q) else None
            if not kind:
                continue
            counts[kind + "_questions"] += 1
            years = {int(y): v for y, v in raw[r["id"]]["answer"].items()}
            for y in TRAIN_YEARS + HELDOUT_YEARS:
                for k in (2, 3):
                    fut = pair(years, y + 1, y + k, y, q)
                    if fut:
                        break
                if not fut:
                    continue
                past = next((p for kp in (1, 2) if (p := pair(years, y - 1, y - 1 - kp, None, q)) and (kp_ := kp)), None)
                past_t2 = None
                if past:
                    past_t2 = next(y - 1 - kp for kp in (1, 2) if pair(years, y - 1, y - 1 - kp, None, q) == past)
                items.append({"item": f"{r['id']}_{y}", "qid": r["id"], "entity": r["entity"], "question": q, "type": kind, "year": y,
                              "A": fut[0], "B": fut[1], "T1": y + 1, "T2": y + k, "pageview": raw[r["id"]]["avg_pageview"],
                              "past": {"A": past[0], "B": past[1], "T1": y - 1, "T2": past_t2} if past else None})
                counts["items"] += 1
                counts["items_with_past"] += bool(past)
        with gzip.open(ROOT / "data" / "lookahead" / f"forecast_{split}.jsonl.gz", "wt", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        counts["questions_with_items"] = len({i["qid"] for i in items})
        stats[split] = dict(counts)
    (run_dir / "stats.json").write_text(json.dumps(stats, indent=1))
    finish_run(run_dir)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
