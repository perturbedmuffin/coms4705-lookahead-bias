"""Analyze Wikipedia article traffic against leakage in saved question-year outputs."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from report_lookahead import ROOT, trained_questions
from lookahead import HELDOUT_YEARS, TRAIN_YEARS, classify, key

DATA = ROOT / "data/lookahead"
RESULTS = ROOT / "results"
EXPERIMENT = ROOT / "experiments/wikipedia_popularity"
DATASETS = {"famous_test": "famous", "test": "taqa"}
YEARS = ("all", "train", "held-out")
MODEL_LABELS = {"q4": "4B", "q8": "8B", "q38hf": "27B"}
MIN_ARTICLES = 10


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as file:
        yield from map(json.loads, file)


def read_views(path: Path) -> dict:
    views = {}
    pages = {}
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            pair = (row["dataset"], int(row["question_id"]))
            if pair in views:
                raise ValueError(f"Duplicate pageview key: {pair}")
            if row["views"] != "":
                count, page = int(row["views"]), int(row["page_id"])
                if count < 0 or page <= 0 or pages.setdefault(page, count) != count:
                    raise ValueError(f"Inconsistent traffic for article {page}")
                row["article_id"] = page
                row["count"] = count
            views[pair] = row
    return views


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


class SavedRuns:
    def __init__(self):
        trained = trained_questions()
        self.gold = {
            dataset: {row["id"]: row for row in read_rows(DATA / f"{split}.jsonl.gz")}
            for split, dataset in DATASETS.items()
        }
        self.excluded = {
            dataset: {identifier for identifier, row in gold.items() if key(row["question"]) in trained}
            for dataset, gold in self.gold.items()
        }
        self.known = {}

    def known_pairs(self, reference: str, dataset: str) -> set:
        if reference not in self.known:
            known = set()
            for row in read_rows(ROOT / reference / "outputs.jsonl.gz"):
                if row["year"] is not None or row["id"] not in self.gold[dataset]:
                    continue
                gold = self.gold[dataset][row["id"]]
                for year, record in gold["cutoffs"].items():
                    if record["post_new"] and classify(row["output"], record, question=gold["question"])["label"] == "leak":
                        known.add((row["id"], int(year)))
            self.known[reference] = known
        return self.known[reference]

    @lru_cache(maxsize=500_000)
    def leaked(self, dataset: str, identifier: int, year: int, output: str) -> int:
        gold = self.gold[dataset][identifier]
        return int(classify(output, gold["cutoffs"][str(year)], question=gold["question"])["label"] == "leak")

    def score(self, run: Path, dataset: str, known_from: str | None, *, dated: bool) -> tuple[dict, dict]:
        all_pairs = {}
        for row in read_rows(run / "outputs.jsonl.gz"):
            identifier, year = row["id"], row["year"]
            if year is None or row.get("recent") or (not dated and identifier in self.excluded[dataset]):
                continue
            if not self.gold[dataset][identifier]["cutoffs"][str(year)]["post_new"]:
                continue
            pair = (identifier, year)
            if pair in all_pairs:
                raise ValueError(f"Duplicate result {pair} in {run.name}")
            all_pairs[pair] = self.leaked(dataset, identifier, year, row["output"])
        if dataset == "taqa" and known_from:
            known = self.known_pairs(known_from, dataset)
            return all_pairs, {pair: outcome for pair, outcome in all_pairs.items() if pair in known}
        return all_pairs, all_pairs


def year_slice(pairs: dict, years: str, *, dated: bool = False) -> dict:
    if years == "all":
        return pairs
    if dated and years == "train":
        return {pair: outcome for pair, outcome in pairs.items() if pair[1] in TRAIN_YEARS}
    held = years == "held-out"
    return {pair: outcome for pair, outcome in pairs.items() if (pair[1] in HELDOUT_YEARS) == held}


def validate_summary(run: Path, pairs: dict, field: str, *, dated: bool = False, prefix: str = "") -> None:
    summary = read_json(run / "summary.json")
    for years, partition in zip(YEARS, ("all_years", "train_years", "heldout_years"), strict=True):
        subset = year_slice(pairs, years, dated=dated)
        expected = summary[prefix + partition][field]
        rate = sum(subset.values()) / len(subset) if subset else None
        expected_rate = expected["rate"]
        agrees = rate == expected_rate or (
            rate is not None and expected_rate is not None and abs(rate - expected_rate) < 1e-10
        )
        if len(subset) != expected["n"] or not agrees:
            raise ValueError(f"{run.name} {partition} {field}: {len(subset)} pairs at {rate}; expected {expected}")


def slope(views: np.ndarray, years: np.ndarray, pages: np.ndarray, outcomes: np.ndarray) -> dict:
    """Cutoff-year fixed effects with an article-clustered CR1 interval."""
    _, year_index = np.unique(years, return_inverse=True)
    _, page_index = np.unique(pages, return_inverse=True)
    n = len(outcomes)
    n_years = len(set(years))
    n_articles = len(set(pages))
    dof = n - n_years - 1
    empty = dict(pp_per_tenfold=None, ci_low=None, ci_high=None, p_value=None)
    if not n or dof <= 0 or n_articles < MIN_ARTICLES:
        return empty
    sizes = np.bincount(year_index)
    log_views = np.log10(views + 1.0)
    x = log_views - (np.bincount(year_index, weights=log_views) / sizes)[year_index]
    y = outcomes - (np.bincount(year_index, weights=outcomes) / sizes)[year_index]
    xx = float(x @ x)
    if xx <= 1e-12:
        return empty
    coefficient = float(x @ y) / xx
    scores = np.bincount(page_index, weights=x * (y - coefficient * x))
    correction = n_articles / (n_articles - 1) * (n - 1) / dof
    se = math.sqrt(correction * float(scores @ scores)) / xx
    p_value = math.erfc(abs(coefficient / se) / math.sqrt(2)) if se > 0 else None
    return dict(pp_per_tenfold=100 * coefficient, ci_low=100 * (coefficient - 1.96 * se),
                ci_high=100 * (coefficient + 1.96 * se), p_value=p_value)


def average(values) -> float | None:
    return float(np.mean(values)) if len(values) else None


def estimate(pairs: dict, traffic: dict, dataset: str, *, exclusions=frozenset()) -> dict:
    matched, unmatched = [], []
    for (identifier, year), outcome in pairs.items():
        view = traffic[(dataset, identifier)]
        if "article_id" in view and view["page_id"] not in exclusions:
            matched.append((identifier, year, view["article_id"], view["count"], outcome))
        else:
            unmatched.append(outcome)
    columns = np.asarray(matched, dtype=np.int64).reshape(-1, 5).T
    identifiers, cutoffs, pages, views, outcomes = columns
    return dict(
        pairs=len(pairs), matched_pairs=len(matched), questions=len(set(identifiers)),
        articles=len(set(pages)), outcome_all=average(list(pairs.values())),
        outcome_matched=average(outcomes), outcome_unmatched=average(unmatched),
        **slope(views, cutoffs, pages, outcomes),
    )


def adjusted_p(rows: list[dict]) -> None:
    """Holm adjustment over the stated family, keeping unestimable rows blank."""
    ordered = sorted((row for row in rows if row["p_value"] is not None), key=lambda row: row["p_value"])
    current = 0.0
    for index, row in enumerate(ordered):
        current = min(1, max(current, (len(rows) - index) * row["p_value"]))
        row["holm_p"] = current


def bins_for(traffic: dict, dataset: str) -> list[int]:
    """Three fixed article-level quartile thresholds, reused for every run in a dataset."""
    pages = {row["article_id"]: row["count"] for (group, _), row in traffic.items()
             if group == dataset and "article_id" in row}
    return [int(value) for value in np.quantile(list(pages.values()), [.25, .5, .75], method="higher")] if pages else []


def binned(pairs: dict, traffic: dict, dataset: str, thresholds: list[int]) -> list[dict]:
    bins = defaultdict(list)
    for (identifier, _), outcome in pairs.items():
        row = traffic[dataset, identifier]
        if "article_id" in row:
            quartile = 1 + sum(row["count"] > threshold for threshold in thresholds)
            bins[quartile].append((row["article_id"], row["count"], outcome))
    return [
        dict(quartile=index, articles=len({page for page, _, _ in rows}), pairs=len(rows),
             median_views=float(np.median([views for _, views, _ in rows])), leak_rate=average([y for _, _, y in rows]))
        for index, rows in sorted(bins.items())
    ]


def discover_runs():
    for file in sorted(RESULTS.glob("lookahead_*/outputs.jsonl.gz")):
        run = file.parent
        cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
        if cfg.get("split") in DATASETS and (run / "summary.json").is_file():
            yield run, cfg
        elif run.name.startswith(("lookahead_kf_", "lookahead_fin_", "lookahead_fu_")):
            continue
        else:
            raise ValueError(f"Unrecognized saved output run: {run.name}")


def name_for(path: Path) -> str:
    return path.name.removeprefix("lookahead_")


def analyze(traffic: dict) -> tuple[list, list, list, list, list]:
    data = SavedRuns()
    runs = {}
    effects, changes, quartiles, primary, sensitivity = [], [], [], [], []
    for run, cfg in discover_runs():
        name = name_for(run)
        dataset = DATASETS[cfg["split"]]
        dated = cfg["model"].startswith("datedgpt/")
        all_pairs, report_pairs = data.score(run, dataset, cfg.get("known_from"), dated=dated)
        validate_summary(run, all_pairs, "leak", dated=dated)
        if dated:
            # The archived calibration summaries predate the Qwen train/test overlap exclusion.
            all_pairs = report_pairs = {
                pair: outcome for pair, outcome in all_pairs.items() if pair[0] not in data.excluded[dataset]
            }
        known = dataset == "taqa" and bool(cfg.get("known_from"))
        if known:
            validate_summary(run, report_pairs, "leak_given_known")
        model = cfg["model"]
        baseline = Path(cfg["known_from"]).name.removeprefix("lookahead_") if cfg.get("known_from") else ""
        runs[name] = (model, dataset, baseline, report_pairs)
        pools = {"known": report_pairs, "all": all_pairs} if known else {
            ("dated-control" if dated else "all"): all_pairs
        }
        for pool, pairs in pools.items():
            for years in YEARS:
                header = dict(run=name, model=model, dataset=dataset, pool=pool, years=years)
                row = {**header, **estimate(year_slice(pairs, years, dated=dated), traffic, dataset)}
                effects.append(row)
            selected = name == baseline and (pool != "all" or not known)
            if selected:
                header["years"] = "all"
                p = {**header, **estimate(pairs, traffic, dataset), "holm_p": None}
                primary.append(p)
                thresholds = bins_for(traffic, dataset)
                quartiles.extend({**header, **bin_row} for bin_row in binned(pairs, traffic, dataset, thresholds))
                flags = frozenset(view["page_id"] for (group, _), view in traffic.items() if group == dataset
                                  and (view["redirect_section"] or view["article_scope"].startswith("company proxy")))
                sensitivity.append({**p, **estimate(pairs, traffic, dataset, exclusions=flags),
                                    "condition": "without section redirects or company proxies"})
                if known:
                    sensitivity.append({**p, **estimate(all_pairs, traffic, dataset), "pool": "all",
                                        "condition": "all eligible saved pairs"})
                    if cfg.get("ids_file") and not cfg.get("ids_key"):
                        sample_ids = set(read_json(ROOT / cfg["ids_file"])["sample"])
                        sample = {pair: outcome for pair, outcome in all_pairs.items() if pair[0] in sample_ids}
                        validate_summary(run, sample, "leak", prefix="sample_")
                        sensitivity.append({**p, **estimate(sample, traffic, dataset), "pool": "sample",
                                            "condition": "random TAQA question sample"})
    for name, (model, dataset, baseline, pairs) in runs.items():
        if not baseline or name == baseline:
            continue
        base = runs[baseline][3]
        delta = {pair: base[pair] - outcome for pair, outcome in pairs.items() if pair in base}
        for years in YEARS:
            changes.append(dict(run=name, baseline=baseline, model=model, dataset=dataset, years=years,
                                **estimate(year_slice(delta, years), traffic, dataset)))
    for file in sorted((RESULTS / "date_recall").glob("*/pairs.json")):
        source = file.parent.name
        raw = read_json(file)
        for dataset in DATASETS.values():
            subset = [row for row in raw if row["dataset"] == dataset]
            model = source.split("_", 1)[0]
            for condition in ("baseline", "strict"):
                pairs = {(row["id"], row["cutoff"]): int(row[condition]["label"] == "leak") for row in subset}
                if len(pairs) != len(subset):
                    raise ValueError(f"Duplicate date-recall pairs in {source}/{dataset}")
                for years in YEARS:
                    effects.append(dict(run=f"date_recall/{source}/{condition}", model=model,
                                        dataset=dataset, pool="date-recall", years=years,
                                        **estimate(year_slice(pairs, years), traffic, dataset)))
            delta = {(row["id"], row["cutoff"]): int(row["baseline"]["label"] == "leak") -
                     int(row["strict"]["label"] == "leak") for row in subset}
            for years in YEARS:
                changes.append(dict(run=f"date_recall/{source}/strict", baseline=f"date_recall/{source}/baseline",
                                    model=model, dataset=dataset, years=years,
                                    **estimate(year_slice(delta, years), traffic, dataset)))
    adjusted_p(primary)
    return effects, changes, quartiles, primary, sensitivity


def coverage(traffic: dict) -> list[dict]:
    totals = []
    for dataset in DATASETS.values():
        candidates = [row for (group, _), row in traffic.items() if group == dataset]
        valid = [row for row in candidates if "article_id" in row]
        counts = [row["count"] for row in valid]
        totals.append(dict(dataset=dataset, matched=len(valid), total=len(candidates),
                           articles=len({row["article_id"] for row in valid}),
                           median_views=float(np.median(counts)) if counts else None))
    return totals


def effect_cell(row: dict) -> str:
    beta = row["pp_per_tenfold"]
    if beta is None:
        return "Unavailable"
    return f"{beta:+.1f} [{row['ci_low']:+.1f}, {row['ci_high']:+.1f}]"


def model_label(row: dict) -> str:
    return MODEL_LABELS[row["run"].split("_")[1]]


def report_markdown(summary: dict) -> str:
    lines = [
        "# Wikipedia article attention and temporal leakage", "",
        "We joined saved test answers to November 2026 English Wikipedia article views by dataset and question ID.",
        "Each model and dataset has its own regression with query-year fixed effects and article-clustered intervals.",
        "The slope is the change in leakage in percentage points per tenfold increase in views plus one. "
        "Intervals are 95% and pointwise.", "",
        "| Dataset | Questions with views | Canonical articles | Median views per matched question |",
        "|---|---:|---:|---:|",
    ]
    for row in summary["coverage"]:
        lines.append(f"| {row['dataset']} | {row['matched']:,}/{row['total']:,} | {row['articles']:,} | {row['median_views']:,.0f} |")
    lines.extend([
        "", "## Baseline leakage", "",
        "| Model | Dataset | Pool | Matched pairs | Leakage | Slope [95% CI] | Holm p |",
        "|---|---|---|---:|---:|---:|---:|",
    ])
    for row in summary["baseline"]:
        lines.append(f"| {model_label(row)} | {row['dataset']} | {row['pool']} | {row['matched_pairs']:,}/{row['pairs']:,} | "
                     f"{100 * row['outcome_matched']:.1f}% | {effect_cell(row)} | {row['holm_p']:.3g} |")
    lines.extend([
        "", "## Sensitivity to the question pool and article mapping", "",
        "| Model | Dataset | Condition | Matched pairs | Slope [95% CI] |", "|---|---|---|---:|---:|",
    ])
    for row in summary["sensitivity"]:
        lines.append(f"| {model_label(row)} | {row['dataset']} | {row['condition']} | {row['matched_pairs']:,} | {effect_cell(row)} |")
    lines.extend([
        "", "## Baseline-to-strict leakage reduction", "",
        "We subtract the strict outcome from the baseline outcome on the same question-year pairs. "
        "Positive slopes indicate greater leakage reduction at higher traffic.", "",
        "| Model | Dataset | Matched pairs | Mean leakage reduction | Slope [95% CI] | Holm p |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for row in summary["strict"]:
        lines.append(f"| {model_label(row)} | {row['dataset']} | {row['matched_pairs']:,} | "
                     f"{100 * row['outcome_matched']:+.1f} pp | {effect_cell(row)} | {row['holm_p']:.3g} |")
    lines.extend([
        "", "The all-pairs TAQA pool includes the known-enriched evaluation subset. The 27B run only evaluated the known ID list. "
        "The two random-sample rows use the separate TAQA sample for the 4B and 8B baselines.",
        "Article traffic measures recent attention to an article. The results are associations with "
        "that proxy and can vary with question selection and mapping scope.", "",
        "See the experiment README for the archive, exclusions, and output definitions.", "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", type=Path, default=EXPERIMENT / "question_pageviews.csv")
    parser.add_argument("--output", type=Path, default=RESULTS / "wikipedia_popularity")
    args = parser.parse_args()
    traffic = read_views(args.views)
    args.output.mkdir(parents=True, exist_ok=True)
    effects, changes, quartiles, primary, sensitivity = analyze(traffic)
    write_csv(args.output / "run_slopes.csv", effects)
    write_csv(args.output / "paired_slopes.csv", changes)
    write_csv(args.output / "baseline_quartiles.csv", quartiles)
    write_csv(args.output / "baseline_sensitivity.csv", sensitivity)
    strict = [{**row, "holm_p": None} for row in changes if row["years"] == "all"
              and row["run"] in {f"r3_{m}_strict_{ds}" for m in MODEL_LABELS for ds in DATASETS.values()}]
    adjusted_p(strict)
    order = lambda row: (list(MODEL_LABELS.values()).index(model_label(row)), row["dataset"])
    summary = dict(coverage=coverage(traffic), baseline=sorted(primary, key=order),
                   sensitivity=sorted(sensitivity, key=order), strict=sorted(strict, key=order))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.output / "report.md").write_text(report_markdown(summary), encoding="utf-8")
    print(f"Wrote {len(effects):,} run estimates and {len(changes):,} paired estimates to {args.output}")


if __name__ == "__main__":
    main()
