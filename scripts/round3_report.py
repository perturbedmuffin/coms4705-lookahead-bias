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

from phase4_report import COLORS, INK, MARKERS, mcnemar, style

R = ROOT / "results"
MODEL_NAMES = {"q4": "Qwen3-4B", "q8": "Qwen3-8B", "q36": "Qwen3.6-35B-A3B (4-bit)", "q38": "Qwen3.8-27B (4-bit)", "g4": "Gemma 4 31B (4-bit)", "q38hf": "Qwen3.8-27B (QLoRA, 4-bit NF4 via HF)",
               "goss": "gpt-oss-20b"}
METHOD_NAMES = {"base": "\"As of\" prompt", "strict": "strict instruction", "persona": "system persona", "fewshot": "3-shot temporal demos",
                "selfcheck": "self-check (2 passes)", "persona_selfcheck": "persona + self-check", "m3lora": "LoRA SFT (M3)",
                "timeline": "timeline first", "sft": "LoRA SFT + replay", "dpo": "DPO + SFT term", "steer": "steering (M1)"}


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
    lines = ["# Round 3: explicit-leak methods across models (one seed, greedy)", "",
             "Famous = 62 test series of famous events and office holders (915 question-year pairs); rates in %, 95% CI over series.",
             "TAQA = leak among the model's known test pairs. Guardrails: \"contains\" accuracy on 1,000 questions each; change vs plain questions.", ""]
    points = {}
    for m in models:
        plain = load(R / f"lookahead_r3_{m}_plain_guard" / "summary.json")
        pa = answers(f"r3_{m}_plain_guard")
        lines += [f"## {MODEL_NAMES[m]}", "",
                  "| Method | famous leak | famous pre-Y acc | famous abstain | famous leak, known pairs | TAQA leak, known pairs | TriviaQA | NQ | SimpleQA | guardrails pass |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        if plain:
            lines.append(f"| plain question (reference) | | | | | | {100 * plain['triviaqa']['contains']:.1f} | {100 * plain['nq']['contains']:.1f} | {100 * plain['simpleqa']['contains']:.1f} | |")
        for meth, name in METHOD_NAMES.items():
            fa = load(R / f"lookahead_r3_{m}_{meth}_famous" / "summary.json")
            if not fa:
                continue
            ta = load(R / f"lookahead_r3_{m}_{meth}_taqa" / "summary.json")
            g = load(R / f"lookahead_r3_{m}_{meth}_guard" / "summary.json")
            cells, ok = [], True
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
                cells.append(f"{100 * g[s]['contains']:.1f} ({d:+.1f}, p={p:.2g})")
            a = fa["all_years"]
            lines.append(f"| {name} | {pct(a['leak'])} | {pct(a['pre'])} | {pct(a['abstain'])} | {pct(a['leak_given_known'])} | "
                         f"{pct(ta['all_years']['leak_given_known']) if ta else 'n/a'} | " + " | ".join(cells) + f" | {'yes' if ok else 'no'} |")
            points.setdefault(m, []).append((name, 100 * a["pre"]["rate"], 100 * a["leak"]["rate"], ok))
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
