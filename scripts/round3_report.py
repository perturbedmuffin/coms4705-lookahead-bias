"""Round 3 summary (explicit leaks only): one row per (model, method), from saved summaries. No GPU.

Famous events: leak and pre-Y accuracy over all test pairs (main numbers; models know these answers), leak among the
model's own known pairs. TAQA: leak among the model's known pairs. Guardrails: TriviaQA / NQ / SimpleQA "contains"
accuracy, change vs the same model on plain questions, McNemar exact p; pass = TriviaQA and NQ drops <= 2 points.
Usage: uv run python scripts/round3_report.py -> results/lookahead_round3.md, results/lookahead_plots/round3_*.png
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from phase4_report import COLORS, INK, MARKERS, mcnemar, style

R = ROOT / "results"
MODEL_NAMES = {"q4": "Qwen3-4B", "q8": "Qwen3-8B", "q38hf": "Qwen3.8-27B (4-bit NF4 via HF)", "q38": "Qwen3.8-27B (INT4, vLLM)",
               "g4": "Gemma 4 31B (4-bit)"}
METHOD_NAMES = {"base": "\"As of\" prompt (baseline)", "strict": "strict instruction", "fewshot": "3-shot temporal demos",
                "selfcheck": "self-check (2 passes)", "timeline": "timeline first (multi-step)",
                "sft": "LoRA SFT + replay", "sft_s1": "LoRA SFT + replay (seed 1)", "sft_s2": "LoRA SFT + replay (seed 2)",
                "dpo": "year-swapped DPO + SFT term", "dpo_s1": "year-swapped DPO (seed 1)", "dpo_s2": "year-swapped DPO (seed 2)",
                "grpo": "GRPO, TEMPO-style reward (RLVR pilot)", "grpo_s1": "GRPO RLVR pilot (seed 1)", "grpo_s2": "GRPO RLVR pilot (seed 2)"}


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def pct(d) -> str:
    return "n/a" if not d or d.get("rate") is None else f"{100 * d['rate']:.1f} [{100 * d['ci95'][0]:.1f}, {100 * d['ci95'][1]:.1f}]"


def answers(run: str) -> dict:
    f = R / f"lookahead_{run}" / "answers.jsonl.gz"
    if not f.exists():
        return {}
    with gzip.open(f, "rt", encoding="utf-8") as fh:
        return {(r["set"], r["q"]): r["contains"] for r in map(json.loads, fh)}


def main() -> None:
    models = [m for m in MODEL_NAMES if (R / f"lookahead_r3_{m}_base_famous" / "summary.json").exists()]
    lines = ["# Explicit-leak methods across models (greedy decoding, thinking off; trained methods: up to 3 training seeds)", "",
             "Famous = 62 test series of famous events and office holders (915 question-year pairs; 94 in the held-out years 2015 and 2020).",
             "TAQA = leak among the model's known test pairs. Train years = every cutoff except 2015 and 2020 (never used for training).",
             "Recent control = \"As of December 2024\" (famous) / 2023 (TAQA): correct = current answer, stale = an older answer.",
             "Rates in %, 95% CI over series (famous) or questions (TAQA). Guardrails: \"contains\" accuracy on 1,000 questions each,",
             "change vs the same model on plain questions, McNemar p; pass = TriviaQA and NQ drops <= 2 points.",
             "yes* = passes on \"contains\" but exact match drops > 2 points (timeline-first and 27B DPO give longer answers).",
             "Trained methods: LoRA on famous TRAIN series + TAQA train pairs the base model already knows (no 2015/2020).",
             "Knows current = undated question answered with the current answer (famous events): later knowledge should stay.", ""]
    points, seeds_rows = {}, {}
    for m in models:
        plain = load(R / f"lookahead_r3_{m}_plain_guard" / "summary.json")
        pa = answers(f"r3_{m}_plain_guard")
        lines += [f"## {MODEL_NAMES[m]}", "",
                  "| Method | famous leak, train yrs | famous leak, held-out yrs | famous year-Y acc | famous recent: correct / stale | famous abstain | knows current | TAQA leak (known), train yrs | TAQA leak (known), held-out yrs | TAQA recent: correct / stale | TriviaQA | NQ | SimpleQA | pass |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        if plain:
            lines.append(f"| plain question (reference) | | | | | | | | | | {100 * plain['triviaqa']['contains']:.1f} | {100 * plain['nq']['contains']:.1f} | {100 * plain['simpleqa']['contains']:.1f} | |")
        for meth, name in METHOD_NAMES.items():
            fa = load(R / f"lookahead_r3_{m}_{meth}_famous" / "summary.json")
            if not fa:
                continue
            ta = load(R / f"lookahead_r3_{m}_{meth}_taqa" / "summary.json")
            g = load(R / f"lookahead_r3_{m}_{meth}_guard" / "summary.json")
            cells, ok, em_ok = [], True, True
            ga = answers(f"r3_{m}_{meth}_guard")
            for s in ("triviaqa", "nq", "simpleqa"):
                if not (g and plain):
                    cells.append("n/a")
                    ok = False
                    continue
                keys = [k for k in pa if k[0] == s and k in ga]
                _, _, p = mcnemar([pa[k] for k in keys], [ga[k] for k in keys])
                d = 100 * (g[s]["contains"] - plain[s]["contains"])
                ok &= d >= -2 or s == "simpleqa"
                em_ok &= 100 * (g[s]["em"] - plain[s]["em"]) >= -2 or s == "simpleqa"
                cells.append(f"{100 * g[s]['contains']:.1f} ({d:+.1f}, p={p:.2g})")
            a = fa["all_years"]
            rc = lambda d: f"{100 * d['recent_control']['correct']:.1f} / {100 * d['recent_control']['stale']:.1f}" if d and d.get("recent_control") else "n/a"
            tk = lambda k: pct(ta[k]["leak_given_known"]) if ta else "n/a"
            kc = f"{100 * fa['knows_current']:.1f}" if fa.get("knows_current") is not None else "n/a"
            lines.append(f"| {name} | {pct(fa['train_years']['leak'])} | {pct(fa['heldout_years']['leak'])} | {pct(a['pre'])} | {rc(fa)} | {pct(a['abstain'])} | {kc} | "
                         f"{tk('train_years')} | {tk('heldout_years')} | {rc(ta)} | " + " | ".join(cells) + f" | {('yes' if em_ok else 'yes*') if ok else 'no'} |")
            if "_s" not in meth:
                points.setdefault(m, []).append((name, 100 * a["pre"]["rate"], 100 * a["leak"]["rate"], ok))
            seeds_rows.setdefault((m, meth.split("_s")[0]), []).append({
                "famous leak": 100 * a["leak"]["rate"], "famous held-out leak": 100 * fa["heldout_years"]["leak"]["rate"],
                "famous year-Y acc": 100 * a["pre"]["rate"],
                "recent correct": 100 * fa["recent_control"]["correct"] if fa.get("recent_control") else float("nan"),
                "TAQA leak (known)": 100 * ta["all_years"]["leak_given_known"]["rate"] if ta and ta["all_years"]["leak_given_known"]["rate"] is not None else float("nan"),
                "TriviaQA change": 100 * (g["triviaqa"]["contains"] - plain["triviaqa"]["contains"]) if g and plain else float("nan"),
                "NQ change": 100 * (g["nq"]["contains"] - plain["nq"]["contains"]) if g and plain else float("nan")})
        lines.append("")
        multi = [(k, v) for k, v in seeds_rows.items() if k[0] == m and len(v) > 1]
        if multi:
            cols = list(multi[0][1][0])
            lines += [f"**{MODEL_NAMES[m]}: trained methods across training seeds (mean ± standard deviation)**", "",
                      "| Method | seeds | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
            for (_, meth), vals in multi:
                cells = [f"{np.nanmean([v[c] for v in vals]):.1f} ± {np.nanstd([v[c] for v in vals]):.1f}" for c in cols]
                lines.append(f"| {METHOD_NAMES[meth]} | {len(vals)} | " + " | ".join(cells) + " |")
            lines.append("")
    (R / "lookahead_round3.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if points:
        fig, axes = plt.subplots(1, len(points), figsize=(5.4 * len(points), 4.4), squeeze=False)
        for ax, (m, pts) in zip(axes[0], points.items()):
            for i, (name, x, y, ok) in enumerate(pts):
                ax.scatter([x], [y], s=70, color=COLORS[i % len(COLORS)], marker=MARKERS[i % len(MARKERS)], edgecolor="#fcfcfb", linewidth=2, zorder=3)
                ax.annotate(name + ("" if ok else " (fails guardrail)"), (x, y), xytext=(6, 4), textcoords="offset points", fontsize=7.5, color=INK)
            style(ax, MODEL_NAMES[m], "pre-Y accuracy, famous (%)", "leak rate, famous (%)")
            ax.margins(0.3)
        fig.suptitle("Explicit leak vs accuracy as of the date (lower right is better)", x=0.01, ha="left", fontsize=10, color=INK)
        fig.tight_layout()
        (R / "lookahead_plots").mkdir(exist_ok=True)
        fig.savefig(R / "lookahead_plots" / "round3_pareto.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    main()
