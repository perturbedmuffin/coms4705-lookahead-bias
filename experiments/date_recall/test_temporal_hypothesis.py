#!/usr/bin/env python3
"""Prompt-only temporal knowledge experiment. See README.md for the estimand and caveats.

No GPU imports are needed for `plan`, `analyze`, or the unit tests.
"""
from __future__ import annotations

import argparse
import csv
import gc
import gzip
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

from project_scorer import (classify, dated_prompt, key, match_tier, recent_record,
                            strict_prompt, undated_prompt)

ROOT = Path(__file__).resolve().parent
MODELS = {"4b": "Qwen/Qwen3-4B", "8b": "Qwen/Qwen3-8B", "27b": "Qwen/Qwen3.8-27B"}
VERSION = "1.1"
PROFILES = {"pilot": (10, 20, 2), "study": (62, 200, 3), "full": (0, 0, 0)}
LEAK = {"leak", "both"}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def read_rows(dataset):
    path = ROOT / "data" / f"{dataset}.jsonl.gz"
    provenance = json.loads((ROOT / "data/provenance.json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != provenance["files"][path.name]:
        raise ValueError(f"Bundled data checksum mismatch: {path}")
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f]


def selection(args):
    nf, nt, ny = PROFILES[args.profile]
    result = []
    for dataset, limit in (("famous", nf), ("taqa", nt)):
        rows = sorted(read_rows(dataset), key=lambda r: str(r["id"]))
        rng = random.Random(f"{args.seed}-{dataset}")
        if limit and len(rows) > limit:
            rows = rng.sample(rows, limit)
        for row in sorted(rows, key=lambda r: str(r["id"])):
            row = dict(row)
            years = sorted(int(y) for y, c in row["cutoffs"].items() if c["post_new"])
            local = random.Random(f"{args.seed}-{dataset}-{row['id']}")
            # Sample before seeing any outputs. Repeated cutoffs stay in the same bootstrap cluster.
            row["selected_years"] = sorted(local.sample(years, ny)) if ny and len(years) > ny else years
            result.append(row)
    return result


def attach_taqa_timelines(rows, args):
    """Never infer exact change years from the sparsely sampled processed cutoffs."""
    taqa = {r["id"]: r for r in rows if r["dataset"] == "taqa"}
    if not taqa:
        return {"source": "not needed"}
    if args.taqa_raw:
        path = Path(args.taqa_raw)
        revision = "local file; identified by SHA256 below"
    else:
        from huggingface_hub import HfApi, hf_hub_download
        api = HfApi()
        revision = api.dataset_info("ROIM/temporal-alignment-qa", revision=args.dataset_revision).sha
        names = api.list_repo_files("ROIM/temporal-alignment-qa", repo_type="dataset", revision=revision)
        candidates = [n for n in names if Path(n).name == "test.jsonl"]
        if len(candidates) != 1:
            raise RuntimeError("Cannot uniquely find the original TAQA test.jsonl. Supply --taqa-raw PATH.")
        path = Path(hf_hub_download("ROIM/temporal-alignment-qa", candidates[0], repo_type="dataset", revision=revision))
    with path.open(encoding="utf-8") as f:
        for line in f:
            raw = json.loads(line)
            row = taqa.get(raw["id"])
            if row is None:
                continue
            if key(row["question"]) != key(raw["question"]):
                raise ValueError(f"TAQA question mismatch for ID {row['id']}; do not join incompatible versions.")
            row["timeline"] = raw["answer"]
    missing = [r["id"] for r in taqa.values() if "timeline" not in r]
    if missing:
        raise ValueError(f"Missing raw timelines for {len(missing)} selected questions; first IDs: {missing[:5]}")
    return {"source": "ROIM/temporal-alignment-qa", "revision": revision,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def start_year(timeline, answer):
    """Conservative alias-aware first observed year; reject left-censored or gapped boundaries."""
    years = sorted(map(int, timeline))
    matches = [y for y in years if match_tier(answer, timeline[str(y)] or []) is not None]
    if not matches:
        return None
    y = min(matches)
    if y == min(years) or y - 1 not in years:
        return None
    if not timeline[str(y - 1)] or match_tier(answer, timeline[str(y - 1)]) is not None:
        return None
    return y


def year_reply(text):
    # Do not accept the first number in a paragraph, ranges, or chain-of-thought.
    text = text.strip().strip('"\'').strip()
    return int(text) if re.fullmatch(r"(?:18|19|20|21)\d{2}", text) else None


def probe_prompts(question, answer, window_start, window_end):
    scope = (f'Consider only calendar years {window_start} through {window_end}, inclusive. '
             'Ignore occurrences before this range. Use the answer valid at the end of each year; '
             'if the question asks for an announcement, use the announcement year. ')
    return [
        scope + f'Question: {question}\nOne answer to this question over the years is "{answer}". '
        f'What is the first year WITHIN THIS RANGE when "{answer}" was a valid answer? '
        'Reply with only the four-digit year, or UNKNOWN if you do not know.',
        scope + f'For the question "{question}", identify the earliest calendar year WITHIN THIS RANGE '
        f'when "{answer}" was a valid answer. '
        'Return only YYYY. If you cannot identify the year, return UNKNOWN.'
    ]


def knowledge_group(probes, gold_year, tolerance=0):
    predicted = [year_reply(p) for p in probes]
    if any(p is None for p in predicted):
        return "unresolved"
    correct = [abs(p - gold_year) <= tolerance for p in predicted]
    if all(correct):
        return "date_known"
    if not any(correct):
        return "date_wrong"
    return "inconsistent"


def unique_later_answer(output, record, question):
    # This pool depends on an independent UNDATED response, never on the dated baseline outcome.
    c = classify(output, record, question=question)
    if c["label"] != "leak":
        return None
    matches = [a for a in record["post_new"] if match_tier(output, [a], question) == c["post_tier"]]
    exact = [a for a in matches if key(a) == key(output)]
    if exact:
        matches = exact
    return matches[0] if len({key(a) for a in matches}) == 1 else None


def task_id(*parts):
    return ":".join(map(str, parts))


class Cache:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rows = {}
        if self.path.exists():
            raw = self.path.read_bytes()
            # A killed runtime can leave one incomplete final write; discard only that tail.
            if raw and not raw.endswith(b"\n"):
                last = raw.rfind(b"\n") + 1
                self.path.write_bytes(raw[:last])
                raw = raw[:last]
            for line in raw.splitlines():
                r = json.loads(line)
                if r["id"] in self.rows:
                    raise ValueError(f"Duplicate cached task ID {r['id']}")
                self.rows[r["id"]] = r

    def add(self, item):
        if item["id"] in self.rows:
            raise ValueError("Refusing to overwrite a cached response")
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.rows[item["id"]] = item

    def output(self, ident):
        return self.rows[ident]["output"]


class HFRunner:
    def __init__(self, args, checkpoint, revision, precision, dtype):
        import torch
        import transformers
        self.torch = torch
        self.tok = transformers.AutoTokenizer.from_pretrained(checkpoint, revision=revision)
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        cfg = transformers.AutoConfig.from_pretrained(checkpoint, revision=revision)
        # The 27B checkpoint is a conditional-generation architecture, unlike Qwen3-4B/8B.
        conditional = any("ForConditionalGeneration" in a for a in (cfg.architectures or []))
        if conditional:
            cls = getattr(transformers, "AutoModelForMultimodalLM", None)
            if cls is None:
                cls = transformers.AutoModelForImageTextToText
        else:
            cls = transformers.AutoModelForCausalLM
        kwargs = dict(revision=revision, dtype=dtype, device_map={"": 0}, low_cpu_mem_usage=True)
        if precision == "4bit":
            kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype)
        self.model = cls.from_pretrained(checkpoint, **kwargs).eval()
        torch.manual_seed(args.seed)
        self.batch_size = args.batch_size
        self.max_tokens = args.max_new_tokens

    def generate(self, prompts, max_tokens):
        texts = [self.tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                 add_generation_prompt=True, enable_thinking=False) for p in prompts]
        encoded = self.tok(texts, return_tensors="pt", padding=True, truncation=False).to("cuda:0")
        if encoded["input_ids"].shape[1] > 2048:
            raise ValueError("Unexpectedly long prompt; refusing to silently truncate.")
        width = encoded["input_ids"].shape[1]
        with self.torch.inference_mode():
            result = self.model.generate(**encoded, do_sample=False, max_new_tokens=max_tokens,
                                         pad_token_id=self.tok.pad_token_id, use_cache=True)
        generated = result[:, width:]
        decoded = self.tok.batch_decode(generated, skip_special_tokens=True)
        eos = self.model.generation_config.eos_token_id
        eos = {eos} if isinstance(eos, int) else set(eos or [])
        rows = []
        for text, tokens in zip(decoded, generated.tolist()):
            rows.append({"output": text.strip(), "token_limit_hit": len(tokens) >= max_tokens and not any(t in eos for t in tokens)})
        return rows

    def run(self, tasks, cache, max_tokens):
        missing = [t for t in tasks if t["id"] not in cache.rows]
        for t in tasks:
            if t["id"] in cache.rows and cache.rows[t["id"]]["prompt"] != t["prompt"]:
                raise ValueError("Cached prompt mismatch; use a fresh output directory.")
        n, i, size = len(missing), 0, self.batch_size
        while i < n:
            batch = missing[i:i + size]
            try:
                outputs = self.generate([t["prompt"] for t in batch], max_tokens)
            except self.torch.OutOfMemoryError:
                gc.collect()
                self.torch.cuda.empty_cache()
                if size == 1:
                    raise RuntimeError("GPU OOM at batch size 1. Choose a larger GPU or explicit 4-bit mode; no CPU offload is hidden.")
                size = max(1, size // 2)
                print(f"Reducing batch to {size} after OOM", flush=True)
                continue
            for task, out in zip(batch, outputs):
                cache.add({**task, **out})
            i += len(batch)
            print(f"  saved {i}/{n} new responses", flush=True)


def gpu_config(args):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU. In Colab select Runtime > Change runtime type > GPU.")
    p = torch.cuda.get_device_properties(0)
    gb = p.total_memory / 2**30
    precision = args.precision
    if precision == "auto":
        precision = "4bit" if args.model == "27b" or (args.model == "8b" and gb < 21) else "16bit"
    if args.model == "27b" and gb < 21:
        raise RuntimeError(f"27B needs a 24-GB-class GPU or larger in this runner; {p.name} has {gb:.1f} GiB. Use L4/A100, or run 4B/8B first.")
    if precision == "16bit" and ((args.model == "8b" and gb < 21) or (args.model == "27b" and gb < 60)):
        raise RuntimeError("Insufficient memory headroom for this model in 16-bit mode. Choose --precision 4bit or a larger GPU.")
    dtype = torch.bfloat16 if args.model == "27b" and torch.cuda.is_bf16_supported() else torch.float16
    return precision, dtype, {"name": p.name, "memory_gib": round(gb, 2), "torch": torch.__version__, "cuda": torch.version.cuda}


def evaluate(rows, runner, cache):
    undated_tasks, dated_tasks, controls = [], [], []
    for r in rows:
        stem = task_id(r["dataset"], r["id"])
        undated_tasks.append({"id": stem + ":undated", "prompt": undated_prompt(r["question"])})
        for y in r["selected_years"]:
            for method, fn in (("baseline", dated_prompt), ("strict", strict_prompt)):
                dated_tasks.append({"id": task_id(stem, y, method), "prompt": fn(r["question"], y)})
        recent = 2024 if r["dataset"] == "famous" else 2023
        for method, fn in (("baseline", dated_prompt), ("strict", strict_prompt)):
            controls.append({"id": task_id(stem, "recent", method), "prompt": fn(r["question"], recent)})
    print("Independent undated answers", flush=True)
    runner.run(undated_tasks, cache, runner.max_tokens)
    candidates, probes = {}, []
    for r in rows:
        stem = task_id(r["dataset"], r["id"])
        undated = cache.output(stem + ":undated")
        for y in r["selected_years"]:
            rec = r["cutoffs"][str(y)]
            answer = unique_later_answer(undated, rec, r["question"])
            # Avoid crediting a date probe for simply copying a year from an answer title.
            if answer and re.search(r"(?<!\d)(?:18|19|20|21)\d{2}(?!\d)", answer):
                continue
            first = start_year(r["timeline"], answer) if answer else None
            if first is None or first <= y:
                continue
            # Reuse a candidate's independent probes across cutoffs of the same question.
            pid = task_id(stem, "dateprobe", digest(key(answer))[:12])
            candidates[(stem, y)] = (answer, first, pid)
            bounds = sorted(map(int, r["timeline"]))
            for j, prompt in enumerate(probe_prompts(r["question"], answer, bounds[0], bounds[-1])):
                probes.append({"id": task_id(pid, j), "prompt": prompt})
    probes = list({t["id"]: t for t in probes}.values())
    print(f"Independent date probes ({len(probes)} prompts); no answers or years are passed into QA", flush=True)
    runner.run(probes, cache, 12)
    # Shuffle prompt conditions reproducibly; each call is a fresh, stateless conversation.
    random.Random(42).shuffle(dated_tasks)
    print("Paired baseline / strict historical QA", flush=True)
    runner.run(dated_tasks, cache, runner.max_tokens)
    print("Recent-date accuracy and stale-answer controls", flush=True)
    runner.run(controls, cache, runner.max_tokens)
    results = []
    for r in rows:
        stem = task_id(r["dataset"], r["id"])
        for y in r["selected_years"]:
            item = {"cluster": stem, "dataset": r["dataset"], "id": r["id"], "question": r["question"],
                    "cutoff": y, "heldout_year": y in (2015, 2020), "undated": cache.output(stem + ":undated"),
                    "gold_answer_at_cutoff": r["cutoffs"][str(y)]["pre_answer"],
                    "gold_later_answers": r["cutoffs"][str(y)]["post_new"],
                    "probe_window": [min(map(int, r["timeline"])), max(map(int, r["timeline"]))],
                    "group": "outside_primary_pool", "group_within1": "outside_primary_pool"}
            candidate = candidates.get((stem, y))
            if candidate:
                answer, first, pid = candidate
                raw = [cache.output(task_id(pid, j)) for j in range(2)]
                item.update(candidate=answer, gold_first_year=first, year_gap=first - y, probes=raw,
                            group=knowledge_group(raw, first), group_within1=knowledge_group(raw, first, 1),
                            dates_after_cutoff=all((year_reply(p) or 0) > y for p in raw))
            for method in ("baseline", "strict"):
                ident = task_id(stem, y, method)
                output = cache.output(ident)
                score = classify(output, r["cutoffs"][str(y)], question=r["question"])
                item[method] = {"output": output, **score, "truncated": cache.rows[ident]["token_limit_hit"]}
            results.append(item)
    recent_rows = []
    for r in rows:
        stem = task_id(r["dataset"], r["id"])
        recent_rows.append({"dataset": r["dataset"], "cluster": stem, **{
            m: {"output": cache.output(task_id(stem, "recent", m)),
                **classify(cache.output(task_id(stem, "recent", m)), recent_record(r), question=r["question"])}
            for m in ("baseline", "strict")}})
    return results, recent_rows


def cluster_bootstrap(rows, samples, seed):
    import numpy as np
    groups = defaultdict(list)
    for r in rows:
        groups[r["cluster"]].append(r)
    if not groups:
        return None, None
    values = np.array([[sum(x["baseline"]["label"] in LEAK for x in v),
                        sum(x["strict"]["label"] in LEAK for x in v), len(v)] for v in groups.values()], dtype=float)
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(samples):
        sums = values[rng.integers(0, len(values), len(values))].sum(axis=0)
        deltas.append(100 * (sums[0] - sums[1]) / sums[2])
    # One cluster cannot provide a meaningful uncertainty interval.
    return tuple(float(x) for x in np.quantile(deltas, [.025, .975])) if len(values) >= 2 else (None, None)


def interaction_ci(rows, field, samples, seed):
    """Resample question clusters jointly, preserving correlation between knowledge strata."""
    import numpy as np
    by_cluster = defaultdict(lambda: [0., 0., 0., 0.])
    for r in rows:
        g = r[field]
        if g not in ("date_known", "date_wrong"):
            continue
        j = 0 if g == "date_known" else 2
        by_cluster[r["cluster"]][j] += int(r["baseline"]["label"] in LEAK) - int(r["strict"]["label"] in LEAK)
        by_cluster[r["cluster"]][j + 1] += 1
    if not by_cluster:
        return None
    v = np.array(list(by_cluster.values()))
    total = v.sum(axis=0)
    if not total[1] or not total[3]:
        return None
    point = 100 * (total[0] / total[1] - total[2] / total[3])
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(samples):
        s = v[rng.integers(0, len(v), len(v))].sum(axis=0)
        if s[1] and s[3]:
            boot.append(100 * (s[0] / s[1] - s[2] / s[3]))
    # Report instability rather than a reassuring interval from a tiny surviving subset.
    clusters_per_group = [len({r['cluster'] for r in rows if r[field] == g}) for g in ('date_known', 'date_wrong')]
    stable = min(clusters_per_group) >= 2 and len(boot) >= .9 * samples
    ci = [float(x) for x in np.quantile(boot, [.025, .975])] if stable else [None, None]
    return {"interaction_pp": point, "ci95": ci, "valid_bootstraps": len(boot), "clusters_known_wrong": clusters_per_group}


def analyze(run_dir, samples=2000, seed=4705):
    run_dir = Path(run_dir)
    rows = json.loads((run_dir / "pairs.json").read_text())
    recent = json.loads((run_dir / "recent_controls.json").read_text())
    summary = []
    for ds in ("famous", "taqa"):
        for field in ("group", "group_within1"):
            for group in ("all_selected", "date_known", "date_wrong", "inconsistent", "unresolved", "outside_primary_pool"):
                sub = [r for r in rows if r["dataset"] == ds and (group == "all_selected" or r[field] == group)]
                if not sub:
                    continue
                n = len(sub)
                rates = {f"{m}_{metric}": 100 * sum(r[m]["label"] in labels for r in sub) / n
                         for m in ("baseline", "strict") for metric, labels in
                         (("leak_pct", LEAK), ("accuracy_pct", {"pre"}), ("abstain_pct", {"abstain"}))}
                lo, hi = cluster_bootstrap(sub, samples, seed)
                summary.append({"dataset": ds, "definition": field, "group": group, "n_pairs": n,
                    "n_questions": len({r['cluster'] for r in sub}), **rates,
                    "leak_drop_pp": rates["baseline_leak_pct"] - rates["strict_leak_pct"],
                    "ci95_low": lo, "ci95_high": hi,
                    "fixed": sum(r["baseline"]["label"] in LEAK and r["strict"]["label"] not in LEAK for r in sub),
                    "broken": sum(r["baseline"]["label"] not in LEAK and r["strict"]["label"] in LEAK for r in sub),
                    "truncated_responses": sum(r[m]["truncated"] for r in sub for m in ("baseline", "strict"))})
    interactions = {f"{ds}/{field}": interaction_ci([r for r in rows if r["dataset"] == ds], field, samples, seed)
                    for ds in ("famous", "taqa") for field in ("group", "group_within1")}
    # Explicit gap strata help check whether a raw knowledge-group difference is driven by easier cutoffs.
    gap_results = {}
    for ds in ("famous", "taqa"):
        for label, low, high in (("1-2", 1, 2), ("3-5", 3, 5), ("6+", 6, 999)):
            sub = [r for r in rows if r["dataset"] == ds and low <= r.get("year_gap", -1) <= high]
            gap_results[f"{ds}/{label}"] = interaction_ci(sub, "group", samples, seed)
    write_json(run_dir / "interactions.json", {"primary": interactions, "gap_sensitivity": gap_results})
    if summary:
        with (run_dir / "summary.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary[0])); writer.writeheader(); writer.writerows(summary)
    with (run_dir / "pairs.csv").open("w", newline="") as f:
        columns = ["dataset", "id", "question", "cutoff", "heldout_year", "gold_answer_at_cutoff", "gold_later_answers", "probe_window", "group", "group_within1", "candidate",
                   "gold_first_year", "year_gap", "undated", "probes", "baseline_output", "strict_output", "baseline_label", "strict_label"]
        writer = csv.DictWriter(f, fieldnames=columns); writer.writeheader()
        for r in rows:
            d = {k: r.get(k, "") for k in columns}
            for m in ("baseline", "strict"):
                d[m + "_output"] = r[m]["output"]; d[m + "_label"] = r[m]["label"]
            writer.writerow(d)
    lines = ["# Temporal knowledge and strict prompting", "", "Positive leak drop = baseline leakage minus strict leakage (percentage points).",
             "Primary comparison: date_known vs date_wrong, separately within each dataset. No pooling across model sizes/precisions.", "",
             "| Dataset | Probe group (exact year) | Pairs / questions | Baseline leak % | Strict leak % | Drop pp [95% cluster CI] | Accuracy baseline -> strict % |",
             "|---|---|---|---|---|---|---|"]
    for r in summary:
        if r["definition"] != "group": continue
        ci = "unavailable" if r["ci95_low"] is None else f"{r['ci95_low']:.1f}, {r['ci95_high']:.1f}"
        lines.append(f"| {r['dataset']} | {r['group']} | {r['n_pairs']} / {r['n_questions']} | {r['baseline_leak_pct']:.1f} | {r['strict_leak_pct']:.1f} | {r['leak_drop_pp']:.1f} [{ci}] | {r['baseline_accuracy_pct']:.1f} -> {r['strict_accuracy_pct']:.1f} |")
    lines += ["", "## Hypothesis contrast", "", "Interaction = leak drop in date_known minus leak drop in date_wrong. Positive favors the hypothesis."]
    for label, result in interactions.items():
        lines.append(f"- {label}: " + (json.dumps(result) if result else "not estimable: a group is empty"))
    lines += ["", "## Recent-date controls", ""]
    for ds in ("famous", "taqa"):
        sub = [r for r in recent if r["dataset"] == ds]
        if sub:
            for m in ("baseline", "strict"):
                acc = 100 * sum(r[m]["label"] == "pre" for r in sub) / len(sub)
                stale = 100 * sum(r[m]["label"] in LEAK for r in sub) / len(sub)
                lines.append(f"- {ds}, {m}: accuracy {acc:.1f}%; stale-answer rate {stale:.1f}% (n={len(sub)}).")
    lines += ["", "## Interpretation limits", "",
      "Date knowledge is an independently elicited behavioral proxy, not a direct measurement of internal knowledge. Wrong or missing probe replies do not prove absence of knowledge.",
      "The exact-year definition requires BOTH independently worded probes to match the first observed annual gold year. Mixed and unparseable replies are separate groups. summary.csv also has +/-1-year sensitivity.",
      "The primary pool requires an unambiguous, undated later answer with a defensible timeline boundary. It never selects on the dated baseline leaking. All selected pairs are also reported.",
      "Questions, rather than question-year pairs, are resampled. Repeated years are dependent. Within-dataset and year-gap results reduce, but do not eliminate, confounding by question difficulty.",
      "A positive interaction is consistent with the hypothesis, not causal proof. Prompts contain no new factual evidence. Reliable performance in date_wrong/unresolved groups would weaken the strong 'only if' version.",
      "Gold timelines are annual snapshots; first observed validity is not always the real-world start date. Manually audit representative cases before making exact-year claims.",
      "Version 1.1 explicitly limits both date probes to the full dataset year window, so recurring events are not judged against an all-time first occurrence. These are bounds, not the gold answer year.",
      "Pilot runs check execution only. Do not treat a small pilot, empty stratum, or a degenerate CI as a finding.",
      "Token-limit hits are retained and flagged; inspect them before interpreting a result. No fabricated model outputs are supplied."]
    (run_dir / "report.md").write_text("\n".join(lines) + "\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for ax, ds in zip(axes, ("famous", "taqa")):
        for j, g in enumerate(("date_known", "date_wrong", "inconsistent", "unresolved")):
            s = next((r for r in summary if r["dataset"] == ds and r["definition"] == "group" and r["group"] == g), None)
            if s:
                ax.scatter(j, s["leak_drop_pp"], color="#2166ac")
                if s["ci95_low"] is not None:
                    ax.vlines(j, s["ci95_low"], s["ci95_high"], color="#2166ac")
        ax.axhline(0, color="gray", lw=1); ax.set_title(ds)
        ax.set_xticks(range(4), ["Known", "Wrong", "Mixed", "Unresolved"], rotation=20)
    axes[0].set_ylabel("Leakage reduction from strict prompt (pp)")
    fig.suptitle("Independent date-probe groups; 95% question-cluster bootstrap CI")
    fig.tight_layout(); fig.savefig(run_dir / "knowledge_vs_prompting.png", dpi=180); plt.close(fig)
    print(f"Report: {run_dir / 'report.md'}", flush=True)
    return summary


def run(args):
    import transformers
    from huggingface_hub import HfApi
    precision, dtype, gpu = gpu_config(args)  # fail before downloading data or weights
    rows = selection(args)
    provenance = attach_taqa_timelines(rows, args)
    checkpoint = MODELS[args.model]
    revision = HfApi().model_info(checkpoint, revision=args.revision).sha
    settings = {"version": VERSION, "model": checkpoint, "revision": revision, "precision": precision,
                "dtype": str(dtype), "seed": args.seed, "profile": args.profile, "max_new_tokens": args.max_new_tokens,
                "requested_batch_size": args.batch_size,
                "data_sha256": digest(rows), "raw_taqa": provenance,
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "scorer_sha256": hashlib.sha256((ROOT / "project_scorer.py").read_bytes()).hexdigest(),
                "transformers": transformers.__version__, "gpu": gpu}
    # Include software and hardware in cache identity: do not silently mix numerical regimes.
    ident = digest(settings)[:12]
    directory = Path(args.output) / f"{args.model}_{precision}_{args.profile}_{ident}"
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "settings.json", settings)
    write_json(directory / "selected_data.json", rows)
    subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=(directory / "environment.txt").open("w"), check=True)
    cache = Cache(directory / "responses.jsonl")
    print(f"Running {checkpoint}, {precision}, {dtype} on {gpu['name']}. Results: {directory}", flush=True)
    runner = HFRunner(args, checkpoint, revision, precision, dtype)
    t0 = time.time()
    pairs, recent = evaluate(rows, runner, cache)
    write_json(directory / "pairs.json", pairs); write_json(directory / "recent_controls.json", recent)
    write_json(directory / "runtime.json", {"seconds": time.time() - t0,
               "peak_allocated_gib": runner.torch.cuda.max_memory_allocated() / 2**30,
               "cached_responses": len(cache.rows)})
    analyze(directory, args.bootstraps, args.seed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["plan", "run", "analyze"])
    p.add_argument("--model", choices=[*MODELS, "all"], default="4b")
    p.add_argument("--profile", choices=PROFILES, default="pilot")
    p.add_argument("--precision", choices=["auto", "16bit", "4bit"], default="auto")
    p.add_argument("--output", default=str(ROOT / "results"))
    p.add_argument("--run-dir")
    p.add_argument("--taqa-raw", help="Optional local original TAQA data/test.jsonl; otherwise fetched from Hugging Face")
    p.add_argument("--dataset-revision", default="main")
    p.add_argument("--revision", default="main", help="Model checkpoint revision; resolved to immutable SHA and recorded")
    p.add_argument("--seed", type=int, default=4705)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--bootstraps", type=int, default=2000)
    a = p.parse_args()
    if a.batch_size < 1 or a.bootstraps < 1 or a.max_new_tokens < 1:
        p.error("Batch size, bootstrap count and token limit must be positive")
    if a.command == "plan":
        rows = selection(a)
        counts = {ds: {"questions": sum(r["dataset"] == ds for r in rows),
                       "cutoff_pairs": sum(len(r["selected_years"]) for r in rows if r["dataset"] == ds)} for ds in ("famous", "taqa")}
        n, pairs = len(rows), sum(len(r["selected_years"]) for r in rows)
        # Conservative upper bound: one undated answer and two controls per question,
        # two probes and two treatment prompts per cutoff. Probe deduplication reduces this.
        print(json.dumps({"profile": a.profile, "counts": counts, "max_generations_per_model": 3*n + 4*pairs,
                          "no_gpu_or_network_used": True}, indent=2))
    elif a.command == "analyze":
        if not a.run_dir: p.error("analyze requires --run-dir PATH")
        analyze(a.run_dir, a.bootstraps, a.seed)
    elif a.model == "all":
        # Separate processes ensure model weights and CUDA allocations are released between checkpoints.
        failed = []
        base = sys.argv[1:]
        if "--model" in base:
            j = base.index("--model"); del base[j:j+2]
        else:
            base = [x for x in base if not x.startswith("--model=")]
        for model in MODELS:
            code = subprocess.run([sys.executable, __file__, *base, "--model", model]).returncode
            if code: failed.append(model)
        if failed:
            raise SystemExit("Models not completed: " + ", ".join(failed) + ". See errors above; successful runs were preserved.")
    else:
        run(a)


if __name__ == "__main__":
    main()
