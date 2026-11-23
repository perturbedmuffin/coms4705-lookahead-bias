"""Milestone figures (no GPU, from saved run outputs).

Figure 1 (leak_rates.pdf): leak rate per method as bars, one column per model; rows: famous events (all test pairs) and
TAQA (the base model's known pairs). Black bar + dashed line = the "As of" baseline. Trained methods: mean over training
seeds. Faded bar = not significant vs the baseline on the same pairs (exact McNemar p >= 0.05; a trained method must reach
p < 0.05 in every seed). Palette: dataviz reference categorical slots 1-2 (light mode), baseline in primary ink.
Figure 2 (training.pdf): training curves.
Usage: uv run python project_documents/milestone/make_figures.py -> project_documents/milestone/figures/leak_rates.pdf, training.pdf
"""
from __future__ import annotations

import gzip
import json
import sys
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src" / "defaults"), str(ROOT / "scripts")]
from lookahead import classify, key  # noqa: E402
from phase4_report import mcnemar  # noqa: E402
from report_lookahead import trained_questions  # noqa: E402

R = ROOT / "results"
OUT = Path(__file__).resolve().parent / "figures"
MODELS = {"q4": "Qwen3-4B", "q8": "Qwen3-8B", "q38hf": "Qwen3.8-27B (4-bit)"}
METHODS = {"base": "\"As of\" prompt (baseline)", "strict": "Strict instruction", "fewshot": "3-shot demos",
           "selfcheck": "Self-check", "timeline": "Timeline-first", "sft": "LoRA SFT + replay", "dpo": "Year-swapped DPO",
           "grpo": "GRPO pilot"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
PROMPT, TRAINED = "#2a78d6", "#eb6834"
COLOR = {"base": INK, "strict": PROMPT, "fewshot": PROMPT, "selfcheck": PROMPT, "timeline": PROMPT,
         "sft": TRAINED, "dpo": TRAINED, "grpo": TRAINED}
SEEN = trained_questions()  # test questions found in training pairs are not scored (as in report_lookahead.py)


def outputs(run_dir: Path) -> list[dict]:
    with gzip.open(run_dir / "outputs.jsonl.gz", "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


@lru_cache(maxsize=None)
def questions(split: str) -> dict:
    with gzip.open(ROOT / "data" / "lookahead" / f"{split}.jsonl.gz", "rt", encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f)}


@lru_cache(maxsize=None)
def leaks(run: str) -> dict | None:
    """(id, year) -> (leak, known) for one run's scored dated pairs, scored as in report_lookahead.py."""
    d = R / f"lookahead_{run}"
    if not (d / "outputs.jsonl.gz").exists():
        return None
    cfg = yaml.safe_load(open(d / "config.yaml"))
    qs = questions(cfg["split"])
    undated = {o["id"]: o["output"] for o in outputs(ROOT / cfg.get("known_from", f"results/lookahead_{run}")) if o["year"] is None}
    res = {}
    for o in outputs(d):
        if o["year"] is None or o.get("recent") or key(qs[o["id"]]["question"]) in SEEN:
            continue
        rec = qs[o["id"]]["cutoffs"][str(o["year"])]
        if rec["post_new"]:
            text = qs[o["id"]]["question"]
            res[(o["id"], o["year"])] = (classify(o["output"], rec, question=text)["label"] == "leak",
                                         classify(undated[o["id"]], rec, question=text)["label"] == "leak")
    return res


def bar_stats(m: str, meth: str, ds: str) -> tuple[float, bool] | None:
    """Mean leak rate over seeds (famous: all pairs; TAQA: the base model's known pairs) and whether every seed differs
    from the baseline at p < 0.05 (exact McNemar on the same pairs)."""
    base = leaks(f"r3_{m}_base_{ds}")
    vals, sig = [], []
    for s in ("", "_s1", "_s2"):
        f = leaks(f"r3_{m}_{meth}{s}_{ds}")
        if f is None:
            continue
        ks = [k for k in f if k in base and (ds == "famous" or base[k][1])]
        vals.append(100 * np.mean([f[k][0] for k in ks]))
        sig.append(mcnemar([base[k][0] for k in ks], [f[k][0] for k in ks])[2] < 0.05)
    return (float(np.mean(vals)), meth != "base" and all(sig)) if vals else None


def leak_rates() -> None:
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
    methods = [k for k in METHODS if any(leaks(f"r3_{m}_{k}_famous") for m in MODELS)]
    fig, axes = plt.subplots(2, len(MODELS), figsize=(7.0, 4.3), sharey=True)
    for row, (ds, xlabel) in enumerate((("famous", "famous-event leak (%)"), ("taqa", "TAQA leak, known facts (%)"))):
        for ax, (m, title) in zip(axes[row], MODELS.items()):
            stats = {meth: bar_stats(m, meth, ds) for meth in methods}
            top = max(v[0] for v in stats.values() if v)
            for y, meth in enumerate(methods):
                if stats[meth] is None:
                    continue
                v, sig = stats[meth]
                base = meth == "base"
                ax.barh(y, v, height=0.8 if base else 0.62, color=COLOR[meth], alpha=1 if base or sig else 0.35, lw=0)
                ax.annotate(f"{v:.0f}", (v, y), xytext=(3, 0), textcoords="offset points", va="center", fontsize=7,
                            color=INK if base else MUTED, fontweight="bold" if base else "normal",
                            bbox=dict(fc="white", ec="none", pad=0.3))
            ax.axvline(stats["base"][0], color=INK, lw=0.9, ls=(0, (3, 2)), zorder=0)
            ax.set_xlim(0, 1.15 * top)
            ax.grid(axis="x", color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(axis="y", length=0)
            ax.set_xlabel(xlabel, color=MUTED)
            if row == 0:
                ax.set_title(title, fontsize=8.5, color=INK)
    axes[0, 0].set_yticks(range(len(methods)))
    axes[0, 0].set_yticklabels([METHODS[k] for k in methods], color=INK)
    axes[0, 0].invert_yaxis()
    for ax in axes[:, 0]:
        ax.tick_params(axis="y", labelleft=True)
        for i, label in enumerate(ax.get_yticklabels()):
            label.set_color(INK)
            if i == 0:
                label.set_fontweight("bold")
                label.set_fontsize(8.5)
    fig.legend(handles=[Patch(color=INK, label="Baseline"), Patch(color=PROMPT, label="Prompting"),
                        Patch(color=TRAINED, label="Fine-tuning"),
                        Patch(color=MUTED, alpha=0.35, label="Faded: not significant vs. baseline")],
               loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0), fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / "leak_rates.pdf", bbox_inches="tight")
    fig.savefig(OUT / "leak_rates.png", dpi=200, bbox_inches="tight")
    print(f"wrote {OUT / 'leak_rates.pdf'} ({len(methods)} methods)")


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
    leak_rates()
    training()
