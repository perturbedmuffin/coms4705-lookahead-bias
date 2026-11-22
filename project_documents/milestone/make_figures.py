"""Milestone figure: leak rate with 95% CIs per method, one panel per model (no GPU, from saved summaries).

Famous = leak over all famous test pairs (bootstrap CI over series); TAQA = leak among the model's known test pairs
(bootstrap CI over questions). Trained methods: the dot is the mean over training seeds and the bar spans the union of the
seeds' intervals. Palette: dataviz reference categorical slots 1-2 (light mode).
Usage: uv run python project_documents/milestone/make_figures.py -> project_documents/milestone/figures/leak_ci.pdf, training.pdf
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results"
OUT = Path(__file__).resolve().parent / "figures"
MODELS = {"q4": "Qwen3-4B", "q8": "Qwen3-8B", "q38hf": "Qwen3.8-27B (4-bit)"}
METHODS = {"base": "\"As of\" prompt (baseline)", "strict": "Strict instruction", "fewshot": "3-shot demos",
           "selfcheck": "Self-check", "timeline": "Timeline-first", "sft": "LoRA SFT + replay", "dpo": "Year-swapped DPO",
           "grpo": "GRPO pilot"}
SERIES = {"famous": ("Famous events: leak, all test pairs", "#2a78d6"), "taqa": ("TAQA: leak among known pairs", "#eb6834")}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def load(run: str):
    p = R / f"lookahead_{run}" / "summary.json"
    return json.loads(p.read_text()) if p.exists() else None


def point(m: str, meth: str, ds: str):
    stats = []
    for s in ("", "_s1", "_s2"):
        sm = load(f"r3_{m}_{meth}{s}_{ds}")
        if sm:
            d = sm["all_years"]["leak" if ds == "famous" else "leak_given_known"]
            stats.append((d["rate"], *d["ci95"]))
    if not stats:
        return None
    a = 100 * np.array(stats)
    return a[:, 0].mean(), a[:, 1].min(), a[:, 2].max()


def main() -> None:
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
    methods = [k for k in METHODS if any(load(f"r3_{m}_{k}_famous") for m in MODELS)]
    fig, axes = plt.subplots(1, len(MODELS), figsize=(7.0, 0.30 * len(methods) + 1.0), sharex=True, sharey=True)
    y = np.arange(len(methods))[::-1]
    for ax, (m, title) in zip(axes, MODELS.items()):
        for j, (ds, (label, color)) in enumerate(SERIES.items()):
            off = 0.13 if j == 0 else -0.13
            for yi, meth in zip(y, methods):
                p = point(m, meth, ds)
                if p is None:
                    continue
                mean, lo, hi = p
                ax.plot([lo, hi], [yi + off] * 2, color=color, lw=1.6, solid_capstyle="round", zorder=2)
                ax.plot([mean], [yi + off], "o", ms=4.5, color=color, mec="white", mew=1.0, zorder=3,
                        label=label if yi == y[0] else None)
        ax.axhline(y[methods.index("sft")] + 0.5, color=MUTED, lw=0.6, ls=(0, (2, 2)))
        ax.set_title(title, fontsize=8.5, color=INK, loc="left")
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(0, 60)
        ax.set_xlabel("leak rate (%)", color=MUTED)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([METHODS[k] for k in methods], color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", ncol=2, frameon=False, bbox_to_anchor=(0.01, 1.0), fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "leak_ci.pdf")
    fig.savefig(OUT / "leak_ci.png", dpi=200)
    print(f"wrote {OUT / 'leak_ci.pdf'} ({len(methods)} methods)")


def training() -> None:
    """Training curves: SFT loss and DPO preference accuracy per model (every seed drawn), and the GRPO pilot's own samples."""
    colors = {"q4": "#2a78d6", "q8": "#eb6834", "q38hf": "#1baf7a"}
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3))
    for ax, (meth, key, ylabel) in zip(axes[:2], (("sft", "loss", "training loss"), ("dpo", "rewards/accuracies", "pairs ranked correctly"))):
        for m, color in colors.items():
            for i, s in enumerate(("", "_s1", "_s2")):
                f = R / f"lookahead_r3_train_{m}_{meth}{s}" / "metrics.jsonl"
                if not f.exists():
                    continue
                recs = [json.loads(line) for line in f.open() if key in line]
                recs = [r for r in recs if key in r and "epoch" in r]
                ax.plot([r["epoch"] for r in recs], [r[key] for r in recs], color=color, lw=1.4 if i == 0 else 0.8,
                        alpha=1 if i == 0 else 0.6, label=MODELS[m] if i == 0 else None)
        ax.set_title(f"({'ab'[meth == 'dpo']}) {'SFT + replay' if meth == 'sft' else 'Year-swapped DPO'}", fontsize=8.5, color=INK, loc="left")
        ax.set_ylabel(ylabel, color=MUTED)
    ax = axes[2]
    for i, s in enumerate(("", "_s1", "_s2")):
        f = R / f"lookahead_r3_train_q4_grpo{s}" / "metrics.jsonl"
        if not f.exists():
            continue
        recs = [r for r in map(json.loads, f.open()) if "tempo/leak_rate" in r]
        w = 5  # moving average over 5 logged steps: each log covers only 64 samples
        x = np.convolve([r["epoch"] for r in recs], np.ones(w) / w, mode="valid")
        for key, ls, label in (("tempo/pre_rate", "-", "correct"), ("tempo/leak_rate", (0, (3, 2)), "leak")):
            ax.plot(x, np.convolve([100 * r[key] for r in recs], np.ones(w) / w, mode="valid"), color=INK, ls=ls,
                    lw=1.4 if i == 0 else 0.8, alpha=1 if i == 0 else 0.5, label=label if i == 0 else None)
    ax.set_title("(c) GRPO pilot (4B samples)", fontsize=8.5, color=INK, loc="left")
    ax.set_ylabel("share of samples (%)", color=MUTED)
    for ax in axes:
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_xlabel("epoch", color=MUTED)
    for ax in (axes[0], axes[2]):  # (a) and (b) share the model legend
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "training.pdf")
    fig.savefig(OUT / "training.png", dpi=200)
    print(f"wrote {OUT / 'training.pdf'}")


if __name__ == "__main__":
    main()
    training()
