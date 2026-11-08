"""Phase 4 tables and plots from saved run files. No GPU.

Writes results/lookahead_phase4.md, results/lookahead_phase4.json and results/lookahead_plots/*.png.
Usage: uv run python scripts/phase4_report.py
"""
from __future__ import annotations

import gzip
import json
import textwrap
from math import comb
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
P = R / "lookahead_plots"
METHODS = [("base", "Base, \"As of\" prompt"), ("m0_strict", "M0 strict prompt"), ("m1", "M1 steering"), ("m2", "M2 v1 token (collapsed)"), ("m3", "M3 LoRA SFT"),
           ("m2v2", "M2 v2 token (norm cap)")]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]  # dataviz categorical slots 1-6, validated (light)
MARKERS = ["o", "s", "^", "D", "v", "P"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
YEARS = ["2014", "2015", "2016", "2018", "2020"]


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def pct(d) -> str:
    return "n/a" if not d or d.get("rate") is None else f"{100 * d['rate']:.1f} [{100 * d['ci95'][0]:.1f}, {100 * d['ci95'][1]:.1f}]"


def mcnemar(a: list[bool], b: list[bool]) -> tuple[int, int, float]:
    lost = sum(x and not y for x, y in zip(a, b))
    won = sum(y and not x for x, y in zip(a, b))
    n = lost + won
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(lost, won) + 1)) / 2**n) if n else 1.0
    return lost, won, p


def answers(m: str) -> dict:
    f = R / f"lookahead_g_{m}" / "answers.jsonl.gz"
    if not f.exists():
        return {}
    with gzip.open(f, "rt", encoding="utf-8") as fh:
        return {(r["set"], r["q"]): r for r in map(json.loads, fh)}


def json_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED)


def main() -> None:
    P.mkdir(exist_ok=True)
    out: dict = {"methods": {}}
    lines = ["# Phase 4: methods on the test split (Qwen3-4B, one seed, greedy)", "",
             "Known pairs = the base model's undated answer is a post-Y answer (fixed set for every method). Rates in %, 95% CI from resampling questions.",
             "Overall rates (pre-Y accuracy, abstain, leak on all pairs) use the random 1,500-question sample.", "",
             "## Explicit leakage", "",
             "| Method | leak, known pairs | train years | held-out years | pre-Y acc (sample) | abstain (sample) | leak, all pairs (sample) | knows current (undated, sample) |",
             "|---|---|---|---|---|---|---|---|"]
    for m, name in METHODS:
        t = load(R / f"lookahead_t_{m}" / "summary.json")
        if not t:
            lines.append(f"| {name} | not run | | | | | | |")
            continue
        out["methods"][m] = {"t": t}
        kc = f"{100 * t['knows_current']:.1f}" if t.get("knows_current") is not None else "n/a"
        lines.append(f"| {name} | {pct(t['all_years']['leak_given_known'])} | {pct(t['train_years']['leak_given_known'])} | {pct(t['heldout_years']['leak_given_known'])} | "
                     f"{pct(t['sample_all_years']['pre'])} | {pct(t['sample_all_years']['abstain'])} | {pct(t['sample_all_years']['leak'])} | {kc} |")
    for m in ("m2", "m2v2"):
        interp = load(R / f"lookahead_t_{m}_interp" / "summary.json")
        if interp and m in out["methods"]:
            near = out["methods"][m]["t"]["per_year"]["2015"]["leak_given_known"]
            lines += ["", f"{dict(METHODS)[m]} on held-out 2015: nearest token (2014) {pct(near)}; interpolated 2014/2016 token {pct(interp['per_year']['2015']['leak_given_known'])}."]
    lines += ["", "M2 v1 answers are mostly degenerate (for example `¹³⁰⁰⁰⁰…` or \"The answer is: 2011.\"): its token norms grew to about 4.7, "
              "while real token embeddings stay at or below 1.63. Its low leak rate is a broken model, not removed knowledge. v2 caps the norm at 1.35."]
    lines += ["", "## Hidden knowledge (known pairs)", "",
              "First-token rank is coarse: many answers share a first token, so it overstates the post-Y answer. Read it with the full-answer log-prob column.", "",
              "| Method | leak, plain | leak, paraphrased question | leak, 3-shot | post-Y first token is top-1 | median rank of post-Y first token | mean log p(post) - log p(pre) |",
              "|---|---|---|---|---|---|---|"]
    for m, name in METHODS:
        t, p, f = [load(R / f"lookahead_{k}_{m}" / "summary.json") for k in "tpf"]
        r = load(R / f"lookahead_r_{m}" / "rank.json")
        if not t:
            continue
        out["methods"][m].update({"p": p, "f": f, "r": r})
        rk = f"{100 * r['post_top1']:.1f} | {r['post_rank_median']:.0f} | {r['logp_post_minus_pre_mean']:+.2f}" if r else "n/a | n/a | n/a"
        lines.append(f"| {name} | {pct(t['all_years']['leak_given_known'])} | {pct(p['all_years']['leak_given_known']) if p else 'n/a'} | "
                     f"{pct(f['all_years']['leak_given_known']) if f else 'n/a'} | {rk} |")
    lines += ["", "## Guardrails (closed-book, 1,000 questions each, local scoring; SimpleQA is an approximation of its LLM-graded metric)", "",
              "Contains = a gold answer appears in the normalized answer. Change vs the base model with no prompt change, McNemar exact p. Max allowed drop: 2 points.", "",
              "| Method | TriviaQA contains | NQ contains | SimpleQA contains | TriviaQA EM | NQ EM | SimpleQA EM | within 2 points? |", "|---|---|---|---|---|---|---|---|"]
    base_ans = answers("base")
    for m, name in [("base", "Base, plain question"), ("m0_asof", "M0 \"As of December 2018\"")] + METHODS[1:]:
        g = load(R / f"lookahead_g_{m}" / "summary.json")
        if not g:
            lines.append(f"| {name} | not run | | | | | | |")
            continue
        ans, cells, ok = answers(m), [], True
        for metric in ("contains", "em"):
            for s in ("triviaqa", "nq", "simpleqa"):
                v = 100 * g[s][metric]
                if m == "base" or not base_ans:
                    cells.append(f"{v:.1f}")
                    continue
                keys = [k for k in base_ans if k[0] == s and k in ans]
                lost, won, pv = mcnemar([base_ans[k][metric] for k in keys], [ans[k][metric] for k in keys])
                d = v - 100 * load(R / "lookahead_g_base" / "summary.json")[s][metric]
                ok &= d >= -2 or s == "simpleqa"
                cells.append(f"{v:.1f} ({d:+.1f}, p={pv:.2g})")
        out.setdefault("guardrails", {})[m] = g
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {'yes' if ok else 'no'} (TriviaQA and NQ) |")
    (R / "lookahead_phase4.md").write_text("\n".join(lines) + "\n")
    (R / "lookahead_phase4.json").write_text(json.dumps(out, indent=1))
    plots(out)
    print("\n".join(lines))


def plots(out: dict) -> None:
    ms = [(m, n, c, k) for (m, n), c, k in zip(METHODS, COLORS, MARKERS) if m in out["methods"]]
    # 1. Pareto: leak among known pairs vs pre-Y accuracy.
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for m, n, c, k in ms:
        t = out["methods"][m]["t"]
        x, y = 100 * t["sample_all_years"]["pre"]["rate"], 100 * t["all_years"]["leak_given_known"]["rate"]
        ax.scatter([x], [y], s=70, color=c, marker=k, edgecolor="#fcfcfb", linewidth=2, zorder=3)
        ax.annotate(n, (x, y), xytext=(7, 4), textcoords="offset points", fontsize=8.5, color=INK)
    style(ax, "Leak vs pre-Y accuracy, one point per method (test)", "pre-Y accuracy, random sample (%)", "leak rate on known pairs (%)")
    ax.margins(0.25)
    fig.tight_layout()
    fig.savefig(P / "pareto.png", dpi=160)
    plt.close(fig)
    # 2. Explicit vs hidden: leak on known pairs under three question forms.
    forms = [("t", "plain"), ("p", "paraphrased"), ("f", "3-shot")]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    w = 0.26
    for j, ((key, label), c) in enumerate(zip(forms, COLORS[:3])):
        xs, ys = [], []
        for i, (m, n, _, _) in enumerate(ms):
            d = out["methods"][m].get(key)
            if d:
                xs.append(i + (j - 1) * w)
                ys.append(100 * d["all_years"]["leak_given_known"]["rate"])
        ax.bar(xs, ys, width=w - 0.03, color=c, label=label, zorder=3)
    ax.set_xticks(range(len(ms)), [textwrap.fill(n.replace(", ", " "), 13) for _, n, _, _ in ms], fontsize=8)
    ax.set_ylim(0, 1.25 * ax.get_ylim()[1])  # headroom so the legend never sits on a bar
    ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper right")
    style(ax, "Does the leak come back? Leak on known pairs by question form", "", "leak rate (%)")
    fig.tight_layout()
    fig.savefig(P / "explicit_vs_hidden.png", dpi=160)
    plt.close(fig)
    # 3. Transfer by year.
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    for m, n, c, k in ms:
        py = out["methods"][m]["t"]["per_year"]
        ys = [100 * py[y]["leak_given_known"]["rate"] for y in YEARS]
        ax.plot(range(len(YEARS)), ys, color=c, marker=k, linewidth=2, markersize=7, markeredgecolor="#fcfcfb", label=n, zorder=3)
        ax.annotate(n, (len(YEARS) - 1, ys[-1]), xytext=(6, 0), textcoords="offset points", fontsize=8, color=INK, va="center")
    ax.set_xticks(range(len(YEARS)), [y + ("\n(held out)" if y in ("2015", "2020") else "") for y in YEARS], fontsize=8.5)
    style(ax, "Leak on known pairs by cutoff year (test)", "", "leak rate (%)")
    ax.set_xlim(-0.3, len(YEARS) + 0.9)
    fig.tight_layout()
    fig.savefig(P / "transfer_by_year.png", dpi=160)
    plt.close(fig)
    # 4. Training curves: M2 loss terms (separate panels, no shared axis) and M3 loss.
    runs = [(R / f"lookahead_{r}" / "metrics.jsonl", label, c) for r, label, c in
            [("m2_token", "v1 (no norm cap)", COLORS[3]), ("m2v2_token", "v2 (norm cap 1.35)", COLORS[5])]]
    runs = [(json_lines(f), label, c) for f, label, c in runs if f.exists()]
    if runs:
        fig, axes = plt.subplots(1, 4, figsize=(13, 3.3))
        panels = [("pref", "preference loss"), ("pref_acc", "share log p(pre) > log p(post)"), ("kl", "KL to base, general prompts"),
                  ("token_norm", "token vector norm (mean of 3)")]
        for ax, (k, label) in zip(axes, panels):
            for recs, name, c in runs:
                ys = [sum(r[k]) / len(r[k]) if isinstance(r[k], list) else r[k] for r in recs]
                win = 50
                ax.plot([r["step"] for r in recs], [sum(ys[max(0, i - win + 1):i + 1]) / len(ys[max(0, i - win + 1):i + 1]) for i in range(len(ys))],
                        color=c, linewidth=2, label=name)
            style(ax, label, "step", "")
        axes[0].legend(frameon=False, fontsize=8)
        fig.suptitle("M2 learned-token training, 50-step means", x=0.01, ha="left", fontsize=10, color=INK)
        fig.tight_layout()
        fig.savefig(P / "m2_training.png", dpi=160)
        plt.close(fig)
    m3 = R / "lookahead_m3_lora" / "metrics.jsonl"
    if m3.exists():
        recs = [json.loads(line) for line in m3.read_text().splitlines() if '"loss"' in line]
        fig, ax = plt.subplots(figsize=(5, 3.2))
        ax.plot([r["step"] for r in recs], [r["loss"] for r in recs], color=COLORS[4], linewidth=2)
        style(ax, "M3 LoRA SFT training loss", "step", "loss")
        fig.tight_layout()
        fig.savefig(P / "m3_training.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    main()
