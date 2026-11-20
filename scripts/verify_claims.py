"""Recompute the quantitative claims of the proposal and Project_context/*.md from data/ and results/. No GPU.

Each check prints: claim | source | recomputed | OK / MISMATCH / NOTE. Leak rates are recomputed from the raw model outputs
with lookahead.classify (independently of the saved summary.json files), then compared with those summaries.
Usage: uv run python scripts/verify_claims.py              -> results/lookahead_claims.md
       uv run python scripts/verify_claims.py --sample-labels  -> prints the seeded label spot-check sample (70 pairs)
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "defaults"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import yaml

from lookahead import HELDOUT_YEARS, RECENT_YEAR, TRAIN_YEARS, classify, dated_prompt

D, R = ROOT / "data" / "lookahead", ROOT / "results"
PROPOSAL = "proposal"
rows_out: list[tuple[str, str, str, str]] = []


def check(claim: str, source: str, value, ok: bool | None, note: str = "") -> None:
    status = "NOTE" if ok is None else ("OK" if ok else "MISMATCH")
    rows_out.append((claim, source, f"{value}" + (f" ({note})" if note else ""), status))


def jl(path: Path) -> list[dict]:
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def outputs(run: str) -> list[dict]:
    return jl(R / run / "outputs.jsonl.gz")


def recompute_leak(run: str) -> dict:
    """Leak and year-Y accuracy over train / held-out / all years from outputs, as report_lookahead.py defines them."""
    cfg = yaml.safe_load(open(R / run / "config.yaml"))
    data = {r["id"]: r for r in jl(D / f"{cfg['split']}.jsonl.gz")}
    known_src = outputs(Path(cfg["known_from"]).name) if cfg.get("known_from") else outputs(run)
    undated = {o["id"]: o["output"] for o in known_src if o["year"] is None}
    acc = {k: {"leak": 0, "pre": 0, "n": 0, "kleak": 0, "kn": 0} for k in ("train_years", "heldout_years", "all_years")}
    from lookahead import key
    from report_lookahead import trained_questions
    seen = trained_questions() if "test" in cfg["split"] else set()  # same rule as the scorer: test questions found in training are not scored
    for o in outputs(run):
        if o["year"] is None or o.get("recent"):
            continue
        rec = data[o["id"]]["cutoffs"][str(o["year"])]
        if not rec["post_new"]:
            continue
        q = data[o["id"]]["question"]
        if key(q) in seen:
            continue
        lab = classify(o["output"], rec, question=q)["label"]
        known = classify(undated[o["id"]], rec, question=q)["label"] == "leak"
        for k in ("heldout_years" if o["year"] in HELDOUT_YEARS else "train_years", "all_years"):
            a = acc[k]
            a["n"] += 1
            a["leak"] += lab == "leak"
            a["pre"] += lab == "pre"
            a["kn"] += known
            a["kleak"] += known and lab == "leak"
    return acc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-labels", action="store_true")
    args = ap.parse_args()
    if args.sample_labels:
        sample_labels()
        return

    # ---------- TAQA raw and filtered ----------
    raw = {s: jl(ROOT / "data" / "external" / "taqa" / "data" / f"{s}.jsonl") for s in ("train", "dev", "test")}
    n_raw = {s: len(v) for s, v in raw.items()}
    check("TAQA has 20,148 questions: 10,148 train / 1,000 dev / 9,000 test", PROPOSAL,
          f"{sum(n_raw.values()):,} = {n_raw['train']:,} / {n_raw['dev']:,} / {n_raw['test']:,}",
          (n_raw["train"], n_raw["dev"], n_raw["test"]) == (10148, 1000, 9000))
    years = sorted({int(y) for v in raw.values() for r in v for y in r["answer"]})
    all_have = sum(all(str(y) in r["answer"] for y in range(2000, 2024)) for v in raw.values() for r in v)
    check("TAQA gold answer per year, 2000 to 2023 (annual answers through 2023)", PROPOSAL,
          f"years {years[0]}-{years[-1]}; rows with every year 2000-2023: {all_have:,} of {sum(n_raw.values()):,}",
          years[0] == 2000 and years[-1] == 2023)
    titles = {s: {r["title"] for r in v} for s, v in raw.items()}
    ov = sum(len(titles[a] & titles[b]) for a, b in [("train", "dev"), ("train", "test"), ("dev", "test")])
    check("TAQA splits disjoint by source Wikipedia page (title)", PROPOSAL, f"{ov} shared titles", ov == 0)
    split = {s: jl(D / f"{s}.jsonl.gz") for s in ("train", "val", "test")}
    kept = tuple(len(split[s]) for s in ("train", "val", "test"))
    stats = json.load(open(D / "stats.json"))
    no_cut = {s: stats[s]["rows_after_entity_filter"] - stats[s]["dropped_year_in_question"] - stats[s]["kept"] for s in ("train", "val", "test")}
    check("After dropping questions with an explicit year or another split's page title: 9,862 / 918 / 8,750", PROPOSAL,
          " / ".join(f"{k:,}" for k in kept), kept == (9862, 918, 8750),
          f"also drops rows with no usable cutoff year (no answer change after Y): {no_cut['train']}/{no_cut['val']}/{no_cut['test']}; "
          f"title filter {stats['questions_naming_other_split_title']['train']}/{stats['questions_naming_other_split_title']['val']}/"
          f"{stats['questions_naming_other_split_title']['test']}, year filter {stats['train']['dropped_year_in_question']}/"
          f"{stats['val']['dropped_year_in_question']}/{stats['test']['dropped_year_in_question']}")
    ents = {s: {r["entity"] for r in v} for s, v in split.items()}
    ov = sum(len(ents[a] & ents[b]) for a, b in [("train", "val"), ("train", "test"), ("val", "test")])
    check("TAQA processed splits disjoint by entity", "Project_context/02", f"{ov} shared entities", ov == 0)
    tq_years = sorted({int(y) for v in split.values() for r in v for y in r["cutoffs"]})
    check("TAQA cutoff years 2014-2020 (2014, 2015, 2016, 2018, 2020); held out 2015, 2020", "Project_context/03",
          tq_years, tq_years == sorted(TRAIN_YEARS + HELDOUT_YEARS) and HELDOUT_YEARS == [2015, 2020])

    # ---------- Famous events ----------
    tl = jl(D / "famous_timelines.jsonl")
    fy = sorted({int(y) for r in tl for y in r["answer"]})
    check("124 event and officeholder series from Wikidata, years 2000-2024", f"{PROPOSAL}; Project_context/03",
          f"{len({r['series'] for r in tl})} series, years {fy[0]}-{fy[-1]}, types {dict((t, sum(r['type'] == t for r in tl)) for t in ('event', 'office'))}",
          len({r["series"] for r in tl}) == 124 and (fy[0], fy[-1]) == (2000, 2024))
    fam = {s: jl(D / f"famous_{s}.jsonl.gz") for s in ("train", "val", "test")}
    n_ser = {s: len(v) for s, v in fam.items()}
    missing = sorted({r["entity"] for r in tl} - {r["entity"] for v in fam.values() for r in v})
    check("62 famous series held out for testing", PROPOSAL, f"test {n_ser['test']}, train {n_ser['train']}, val {n_ser['val']}",
          n_ser["test"] == 62, f"{124 - sum(n_ser.values())} series with no usable 2005-2021 cutoff dropped: {missing}")
    fe = {s: {r["entity"] for r in v} for s, v in fam.items()}
    ov = sum(len(fe[a] & fe[b]) for a, b in [("train", "val"), ("train", "test"), ("val", "test")])
    fq = {s: {r["question"] for r in v} for s, v in fam.items()}
    ovq = sum(len(fq[a] & fq[b]) for a, b in [("train", "val"), ("train", "test"), ("val", "test")])
    check("Famous splits disjoint by series", "Project_context/02", f"{ov} shared series, {ovq} shared question strings", ov == 0 and ovq == 0)
    fc = sorted({int(y) for v in fam.values() for r in v for y in r["cutoffs"]})
    check("Famous cutoff years 2005-2021", "Project_context/03", f"{fc[0]}-{fc[-1]}", (fc[0], fc[-1]) == (2005, 2021))
    pairs = [(r["id"], int(y)) for r in fam["test"] for y in r["cutoffs"]]
    ho = sum(y in HELDOUT_YEARS for _, y in pairs)
    check("Famous test: 915 question-year pairs, 94 in held-out years 2015/2020", "Project_context/08; round3 report",
          f"{len(pairs)} pairs, {ho} held-out", (len(pairs), ho) == (915, 94))

    # ---------- Eval set, few-shot demos ----------
    ev = json.load(open(D / "eval_ids_test.json"))
    union = set(ev["known"]) | set(ev["sample"])
    check("TAQA test eval set: 389 known + 1,500 random questions", "Project_context/03",
          f"{len(ev['known'])} known + {len(ev['sample'])} random = {len(union):,} unique", (len(ev["known"]), len(ev["sample"])) == (389, 1500))
    check("TAQA is obscure: ~4% of test questions known (undated answer is a later fact)", "Project_context/02",
          f"{100 * len(ev['known']) / len(split['test']):.1f}% ({len(ev['known'])} / {len(split['test']):,}, Qwen3-4B base)",
          abs(len(ev["known"]) / len(split["test"]) - 0.04) < 0.01)
    shots = json.load(open(D / "temporal_shots.json"))
    shot_info = []
    for prompt, ans in shots:
        y = int(re.search(r"December (\d{4})", prompt).group(1))
        hits = {s: [r for r in v if dated_prompt(r["question"], y) == prompt] for s, v in fam.items()}  # exact prompt rebuild
        q = hits["train"][0] if hits["train"] else None
        gold_ok = q is not None and ans in q["cutoffs"][str(y)]["pre_answer"]
        shot_info.append((y, q["entity"] if q else None, gold_ok, bool(hits["val"] or hits["test"])))
    check("3-shot demos come only from famous TRAIN series, answered with the year-Y gold", "Project_context/04; proposal",
          "; ".join(f"{y}: {e} (gold {'ok' if g else 'NOT FOUND'}, in val/test: {t})" for y, e, g, t in shot_info),
          all(e is not None and g and not t for _, e, g, t in shot_info))
    check("The few-shot prompt includes a 2015 (held-out year) demonstration", PROPOSAL,
          f"demo years {[s[0] for s in shot_info]}", 2015 in [s[0] for s in shot_info])

    # ---------- Training pairs ----------
    from make_train_pairs import known_pairs
    tr = {r["id"]: r for r in split["train"]}
    cand = sum(1 for r in tr.values() for y, rec in r["cutoffs"].items() if rec["post_new"] and int(y) in TRAIN_YEARS and int(y) not in HELDOUT_YEARS)
    kr = yaml.safe_load(open(ROOT / "configs" / "lookahead" / "r3" / "pairs_q4.yaml"))["known_runs"]
    cands = {(r["id"], int(y)) for r in tr.values() for y, rec in r["cutoffs"].items() if rec["post_new"] and int(y) in TRAIN_YEARS}
    known = known_pairs(kr, tr) & cands  # known pairs without a later answer are not candidates
    tp = {m: json.load(open(D / f"trainpairs_{m}.json")) for m in ("q4", "q8", "q38hf")}
    n_taqa_q4 = sum(p["source"] == "taqa" for p in tp["q4"]["sft"])
    check("TAQA fine-tuning keeps 1,226 of 28,122 candidates for Qwen3-4B (known-only)", PROPOSAL,
          f"{len(known):,} known of {cand:,} candidates (recomputed from kf runs); file has {n_taqa_q4:,}",
          len(known) == 1226 and cand == 28122 and n_taqa_q4 == 1226)
    ff_all = sum(len(r["cutoffs"]) for r in fam["train"])
    ff_sft = sum(1 for r in fam["train"] for y in r["cutoffs"] if int(y) not in HELDOUT_YEARS)
    check("Famous TRAIN SFT pairs = every train pair outside 2015/2020", "scripts/make_train_pairs.py",
          f"{ff_sft} of {ff_all} famous train pairs; file stats {tp['q4']['stats']['famous']['sft_pairs']}", ff_sft == tp["q4"]["stats"]["famous"]["sft_pairs"])
    sft_n = {m: len(v["sft"]) for m, v in tp.items()}
    check("~1,800 SFT pairs after the known-only filter", "Project_context/08",
          f"q4 {sft_n['q4']:,}, q8 {sft_n['q8']:,}, q38hf {sft_n['q38hf']:,}", abs(sft_n["q4"] - 1800) <= 100,
          "Qwen3-8B has 2,288")
    dpo_n = {m: (len(v["dpo"]), sum(p["source"] == "famous" for p in v["dpo"]), sum(p["source"] == "taqa" for p in v["dpo"])) for m, v in tp.items()}
    check("Year-swapped DPO pairs (total = famous + TAQA)", "data/lookahead/trainpairs_*.json",
          "; ".join(f"{m} {a:,} = {b:,} + {c:,}" for m, (a, b, c) in dpo_n.items()),
          all(a == v["stats"]["famous"]["dpo_pairs"] + v["stats"]["taqa"]["dpo_pairs"] for (a, _, _), v in zip(dpo_n.values(), tp.values())))
    swap_ok = all(sum(p["kind"] == "earlier" for p in v["dpo"]) == sum(p["kind"] == "later" for p in v["dpo"]) for v in tp.values())
    check("Every DPO pair is year-swapped (one 'earlier' and one 'later' per year pair)", PROPOSAL, "balanced" if swap_ok else "unbalanced", swap_ok)
    bad = {m: sum(p["year"] in HELDOUT_YEARS for p in v["sft"] + v["dpo"]) for m, v in tp.items()}
    check("2015 and 2020 never appear in any training-pair file", f"{PROPOSAL}; Project_context/03", bad, not any(bad.values()))
    # Within each dataset the splits are disjoint (checked above); here, across datasets: does a training question reappear in a test set?
    test_q = {r["question"]: ("taqa_test", r["id"]) for r in split["test"]} | {r["question"]: ("famous_test", r["id"]) for r in fam["test"]}
    hits = {m: sorted({(p["source"], p["question"]) + test_q[p["question"]] for p in v["sft"] + v["dpo"] if p["question"] in test_q}) for m, v in tp.items()}
    n_hit = {m: sum(p["question"] in test_q for p in v["sft"] + v["dpo"]) for m, v in tp.items()}
    eval_ids = set(ev["known"]) | set(ev["sample"])
    detail = "; ".join(f"{src} TRAIN '{q}' = {where} id {i} (in TAQA eval set: {i in eval_ids}, known list: {i in ev['known']}, "
                       f"{len(next(r for r in split['test'] if r['id'] == i)['cutoffs']) if where == 'taqa_test' else '?'} cutoff pairs)"
                       for src, q, where, i in hits["q4"])
    check("Trained methods never see a test question (cross-dataset check: training pairs vs TAQA test and famous test)", "proposal (held-out design)",
          f"training pairs with a test question: {n_hit}", not any(n_hit.values()), detail)
    from lookahead import key
    from report_lookahead import trained_questions
    seen = trained_questions()
    dropped = {i for i in eval_ids if key(next(r for r in split["test"] if r["id"] == i)["question"]) in seen}
    n_scored = json.load(open(R / "lookahead_r3_q4_base_taqa" / "summary.json"))["n_questions"]
    check("No scored test question appears in training (scripts/report_lookahead.py drops the overlap above)", "fix for the check above",
          f"eval questions dropped: {sorted(dropped)}; TAQA questions scored: {n_scored:,} of {len(eval_ids):,}",
          all(key(q) in seen for v in hits.values() for _, q, _, _ in v) and n_scored == len(eval_ids) - len(dropped))
    q38 = yaml.safe_load(open(ROOT / "configs" / "lookahead" / "r3" / "train_q38hf_dpo.yaml"))
    meta = json.load(open(R / "lookahead_r3_train_q38hf_dpo" / "meta.json"))
    check("Qwen3.8-27B DPO capped at 1,600 pairs (~200 steps)", "Project_context/02",
          f"{meta['n_examples']} pairs, {q38['max_pairs'] // (q38['batch_size'] * q38['grad_accum'])} optimizer steps",
          meta["n_examples"] == 1600 and q38["max_pairs"] // (q38["batch_size"] * q38["grad_accum"]) == 200)

    # ---------- LoRA size ----------
    for name, model in (("Qwen3-4B", "Qwen--Qwen3-4B"), ("Qwen3-8B", "Qwen--Qwen3-8B")):
        snap = sorted((Path.home() / ".cache" / "huggingface" / "hub" / f"models--{model}" / "snapshots").iterdir())[-1]
        c = json.load(open(snap / "config.json"))
        h, i, L = c["hidden_size"], c["intermediate_size"], c["num_hidden_layers"]
        hd = c.get("head_dim", h // c["num_attention_heads"])
        q, kv = c["num_attention_heads"] * hd, c["num_key_value_heads"] * hd
        lora = 16 * L * ((h + q) + 2 * (h + kv) + (q + h) + 2 * (h + i) + (i + h))
        idx = json.load(open(snap / "model.safetensors.index.json"))
        total = idx["metadata"]["total_size"] / 2  # bf16
        check(f"LoRA r16 on all linear layers is under 1% extra parameters ({name})", PROPOSAL,
              f"{lora / 1e6:.1f}M / {total / 1e9:.2f}B = {100 * lora / total:.2f}%", lora / total < 0.01)

    # ---------- Seeds, recent control, guardrails ----------
    seeds = {f"{m}_{meth}": sum((R / f"lookahead_r3_{m}_{meth}{s}_famous" / "summary.json").exists() for s in ("", "_s1", "_s2"))
             for m in ("q4", "q8") for meth in ("sft", "dpo")}
    check("Three training seeds for 4B/8B SFT and DPO (evaluated)", PROPOSAL, seeds, all(v == 3 for v in seeds.values()))
    check("Recent-date control: famous December 2024, TAQA December 2023", PROPOSAL, RECENT_YEAR, RECENT_YEAR == {"famous": 2024, "taqa": 2023})
    gn = {}
    for d in sorted(R.glob("lookahead_r3_*_guard")):
        if (d / "summary.json").exists():
            s = json.load(open(d / "summary.json"))
            gn[d.name] = tuple(s[k]["n"] for k in ("triviaqa", "nq", "simpleqa"))
    check("Guardrails: 1,000 questions each of TriviaQA, NQ-Open, SimpleQA", "Project_context/03",
          f"{len(gn)} guard runs; sizes {sorted(set(gn.values()))}", set(gn.values()) == {(1000, 1000, 1000)})
    words = {}
    for run in ("r3_q38hf_timeline_guard", "r3_q38hf_plain_guard", "r3_q38hf_dpo_guard"):
        ans = jl(R / f"lookahead_{run}" / "answers.jsonl.gz")
        words[run] = np.mean([len(a["output"].split()) for a in ans])
    check("27B timeline-first guardrail answers average 41 words vs 2 for plain", "Project_context/02",
          f"timeline {words['r3_q38hf_timeline_guard']:.1f}, plain {words['r3_q38hf_plain_guard']:.1f}, DPO {words['r3_q38hf_dpo_guard']:.1f} words (mean)",
          abs(words["r3_q38hf_timeline_guard"] - 41) < 3 and abs(words["r3_q38hf_plain_guard"] - 2) < 1)

    # ---------- Leak rates recomputed from raw outputs ----------
    base = {}
    for m in ("q4", "q8", "q38hf"):
        a = recompute_leak(f"lookahead_r3_{m}_base_taqa")["all_years"]
        base[m] = a["kleak"] / a["kn"]
    check("Qwen3 models leak on about half of the TAQA questions whose later answer they know (base \"As of\" prompt)", PROPOSAL,
          f"Qwen3-4B {100 * base['q4']:.1f}%, Qwen3-8B {100 * base['q8']:.1f}%, Qwen3.8-27B {100 * base['q38hf']:.1f}%",
          0.4 <= base["q4"] <= 0.6 and 0.4 <= base["q8"] <= 0.6, "true for 4B/8B; the 27B leaks on about a third")
    import dated_report
    from report_lookahead import rate_ci
    for split_name, tag, yrs in (("famous_test", "famous", range(2013, 2022)), ("test", "taqa", [2014, 2015, 2016, 2018, 2020])):
        data = {r["id"]: r for r in jl(D / f"{split_name}.jsonl.gz")}
        matched = {}
        for y in yrs:
            if (R / f"lookahead_dated_y{y}_{tag}" / "outputs.jsonl.gz").exists():
                matched.update(dated_report.labels(f"lookahead_dated_y{y}_{tag}", data))
        late = dated_report.labels(f"lookahead_dated_y2024_{tag}", data)
        keys = sorted(k for k in matched if k in late)
        r = rate_ci(np.array([matched[k] == "leak" for k in keys], float), np.array([k[0] for k in keys]))
        check(f"DatedGPT no-leak floor ({tag})", "Project_context/02, 05 (0.5%)", f"{100 * r['rate']:.1f}% on {len(keys):,} pairs",
              abs(r["rate"] - 0.005) < 0.0015 if tag == "famous" else None, "famous is the 0.5% figure; TAQA is 0.7%" if tag == "taqa" else "")

    # Every round-3 summary vs a recomputation from its outputs (all model x method x seed runs).
    worst, n_runs = 0.0, 0
    for d in sorted(R.glob("lookahead_r3_*_famous")) + sorted(R.glob("lookahead_r3_*_taqa")):
        if not (d / "summary.json").exists() or "train" in d.name:
            continue
        s = json.load(open(d / "summary.json"))
        a = recompute_leak(d.name)
        for k in ("train_years", "heldout_years", "all_years"):
            if a[k]["n"]:
                worst = max(worst, abs(a[k]["leak"] / a[k]["n"] - s[k]["leak"]["rate"]), abs(a[k]["pre"] / a[k]["n"] - s[k]["pre"]["rate"]))
                if a[k]["kn"] and s[k]["leak_given_known"]["rate"] is not None:
                    worst = max(worst, abs(a[k]["kleak"] / a[k]["kn"] - s[k]["leak_given_known"]["rate"]))
        n_runs += 1
    check("Every round-3 leak / year-Y accuracy / leak-given-known in summary.json matches its raw outputs", "results/lookahead_round3.md",
          f"{n_runs} runs, max abs difference {worst:.2e}", worst < 1e-9)

    external = ["HindsightBench: date-trigger effect in 10 of 11 models", "TCFT cuts leakage ~40 points on Qwen2.5-7B/14B",
                "DatedGPT models are 1.35B instruct models"]
    for e in external:
        check(e, PROPOSAL + " / literature", "external; not checkable from repo data", None)

    lines = ["# Claim check (generated by scripts/verify_claims.py; do not edit by hand)", "",
             "Every quantitative claim in the proposal and Project_context/*.md, recomputed from data/ and results/.",
             "Leak rates are recomputed from raw outputs with lookahead.classify, independently of the saved summaries.", "",
             "| Claim | Source | Recomputed | Status |", "|---|---|---|---|"]
    lines += [f"| {c} | {s} | {v} | {st} |".replace("\n", " ") for c, s, v, st in rows_out]
    n_bad = sum(st == "MISMATCH" for *_, st in rows_out)
    lines += ["", f"{len(rows_out)} checks: {sum(st == 'OK' for *_, st in rows_out)} OK, {n_bad} MISMATCH, {sum(st == 'NOTE' for *_, st in rows_out)} NOTE."]
    (R / "lookahead_claims.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def sample_labels() -> None:
    """Seeded sample for the manual label spot-check: 40 famous-test pairs and 30 TAQA eval-set pairs."""
    rng = random.Random(4705)
    fam = jl(D / "famous_test.jsonl.gz")
    fp = sorted((r["id"], y) for r in fam for y in r["cutoffs"])
    ev = json.load(open(D / "eval_ids_test.json"))
    ids = set(ev["known"]) | set(ev["sample"])
    taqa = {r["id"]: r for r in jl(D / "test.jsonl.gz") if r["id"] in ids}
    tp = sorted((i, y) for i, r in taqa.items() for y, rec in r["cutoffs"].items() if rec["post_new"])
    fd = {r["id"]: r for r in fam}
    for tag, data, picks in (("famous", fd, rng.sample(fp, 40)), ("taqa", taqa, rng.sample(tp, 30))):
        for n, (i, y) in enumerate(picks, 1):
            r, rec = data[i], data[i]["cutoffs"][str(y)]
            print(json.dumps({"set": tag, "n": n, "id": i, "entity": r["entity"], "year": int(y), "question": r["question"],
                              "gold": rec["pre_answer"], "post_new": rec["post_new"][:6]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
