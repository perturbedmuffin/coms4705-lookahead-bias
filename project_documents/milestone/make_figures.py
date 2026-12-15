"""Milestone figures (no GPU, from saved run outputs).

Figure 1 (leak_rates.pdf): leak rate per method as bars, one column per model; rows: famous events (all test pairs) and
TAQA (the base model's known pairs). Black bar + dashed line = the "As of" baseline. Trained methods: mean over training
seeds. A "*" after the value = not significant vs the baseline on the same pairs (exact McNemar p >= 0.05; a trained method
must reach p < 0.05 in every seed). Palette: dataviz reference categorical slots 1-2 (light mode), baseline in primary ink.
Usage: uv run python project_documents/milestone/make_figures.py -> project_documents/milestone/figures/leak_rates.pdf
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


def leak_rates(out: Path = OUT, size: tuple[float, float] = (7.0, 4.3), font: float = 8, final: bool = False) -> None:
    """Defaults draw the milestone figure; final=True (final report, page width) puts one x label per row, widens the gaps
    between panels, marks "not significant" with a degree sign (the report's tables use * for something else) and moves
    a value label that would cover its panel's dashed baseline to just past the line."""
    ns = "°" if final else "*"
    out.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "font.size": font, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
    methods = [k for k in METHODS if any(leaks(f"r3_{m}_{k}_famous") for m in MODELS)]
    fig, axes = plt.subplots(2, len(MODELS), figsize=size, sharey=True)
    labels = []
    for row, (ds, xlabel) in enumerate((("famous", "famous-event leak (%)"), ("taqa", "TAQA leak, known facts (%)"))):
        for col, (ax, (m, title)) in enumerate(zip(axes[row], MODELS.items())):
            stats = {meth: bar_stats(m, meth, ds) for meth in methods}
            top = max(v[0] for v in stats.values() if v)
            for y, meth in enumerate(methods):
                if stats[meth] is None:
                    continue
                v, sig = stats[meth]
                base = meth == "base"
                ax.barh(y, v, height=0.8 if base else 0.62, color=COLOR[meth], lw=0)
                ann = ax.annotate(f"{v:.0f}" + ("" if base or sig else ns), (v, y), xytext=(3, 0), textcoords="offset points", va="center", fontsize=font - 1,
                            color=INK if base else MUTED, fontweight="bold" if base else "normal",
                            bbox=dict(fc="white", ec="none", pad=0.3))
                labels.append((ax, ann, stats["base"][0]))
            ax.axvline(stats["base"][0], color=INK, lw=0.9, ls=(0, (3, 2)), zorder=0)
            ax.set_xlim(0, 1.15 * top)
            ax.grid(axis="x", color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(axis="y", length=0)
            if not final or col == 1:
                ax.set_xlabel(xlabel, color=MUTED)
            if row == 0:
                ax.set_title(title, fontsize=font + 0.5, color=INK)
    axes[0, 0].set_yticks(range(len(methods)))
    axes[0, 0].set_yticklabels([METHODS[k] for k in methods], color=INK)
    axes[0, 0].invert_yaxis()
    for ax in axes[:, 0]:
        ax.tick_params(axis="y", labelleft=True)
        for i, label in enumerate(ax.get_yticklabels()):
            label.set_color(INK)
            if i == 0:
                label.set_fontweight("bold")
                label.set_fontsize(font + 0.5)
    fig.legend(handles=[Patch(color=INK, label="Baseline"), Patch(color=PROMPT, label="Prompting"),
                        Patch(color=TRAINED, label="Fine-tuning"),
                        Patch(color="none", label=f"{ns} not significant vs. baseline")],
               loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0), fontsize=font)
    fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=2.2 if final else None)
    if final:
        r, pad = fig.canvas.get_renderer(), 3 * fig.dpi / 72
        for ax, ann, b in labels:
            x0, x1 = ann.get_window_extent(r).intervalx
            if x0 - pad <= ax.transData.transform((b, 0))[0] <= x1 + pad:
                ann.xy = (b, ann.xy[1])
    fig.savefig(out / "leak_rates.pdf", bbox_inches="tight")
    fig.savefig(out / "leak_rates.png", dpi=200, bbox_inches="tight")
    print(f"wrote {out / 'leak_rates.pdf'} ({len(methods)} methods)")


if __name__ == "__main__":
    leak_rates()
