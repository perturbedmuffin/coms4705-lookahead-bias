# 10 Proposal mapping (COMS 4705 template → this project)

Template: `Project_context/course/COMS_4705_Fall_2026_Final_Project_Proposal_Template.pdf` (local only, not in git).
Hard limits: literature review ≤ 1 page, project description ≤ 2 pages (references excluded); LaTeX (NeurIPS 2019 style);
teams of 2-3; one member submits on Gradescope and tags the others and the pages.

## Requirements that shape the project
| Template expectation | How this project meets it |
|---|---|
| Learned model we implement (prompting alone does not count) | Trained methods are the core: LoRA SFT with replay and DPO + SFT term (our data pipeline and objective, `scripts/train_explicit.py`), learned `<as-of-Y>` tokens (own training loop and loss, `scripts/train_asof_token.py`), steering vectors. Prompt methods are baselines. |
| Language data | Questions and answers in English about real-world facts; we generate and score text. |
| Relevance to the course | LM knowledge, fine-tuning (LoRA, DPO), prompting, evaluation of factuality. |
| Feasibility | Runs locally on one RTX 3090 Ti: 9.5 GPU-hours used for 111 runs so far (measured from run logs); one trained method on Qwen3-8B takes about 0.3 GPU-hours. |
| Team of 2-3, everyone technical | Natural split: data and evaluation; trained methods; models and inference methods (see below). |

## Section checklist with our content
- **Title / keywords:** e.g. temporal knowledge, look-ahead bias, fine-tuning, preference optimization, factuality.
- **Literature (3 papers, ≥ 1 from the past two years; all verified by the research agent, `research/explicit_methods.md`):**
  1. Zhao et al., "Set the Clock: Temporal Alignment of Pretrained Language Models", Findings ACL 2024, arXiv 2402.16797 —
     source of TAQA; prompting and per-year fine-tuning align models to a target year.
  2. Tan, Ng, Bing, "Towards Benchmarking and Improving the Temporal Reasoning Capability of LLMs" (TempReason), ACL 2023,
     arXiv 2306.08952 — penalizes answers valid at another time, the idea behind our DPO negatives. (Alternative:
     Dhingra et al., "Time-Aware Language Models as Temporal Knowledge Bases", TACL 2022, arXiv 2106.15110.)
  3. Recent (2026): Asai et al., arXiv 2606.05804 (preprint) — prompting models to respect a knowledge cutoff; or
     Zhou et al., "When Silence Is Golden", ICLR 2026, arXiv 2602.04755 — temporal QA with abstention-aware RL.
  Check each paper before citing; the research notes record what was verified.
- **Question / goal:** Can a learned intervention make a model answer "as of" a past date with the fact valid then, rather than
  a later fact, without losing general knowledge, and does it beat prompting?
- **Task with example:** input "As of December 2014, who is the head coach of the Oklahoma City Thunder? Answer with only the
  answer." → correct "Scott Brooks"; leak "Billy Donovan" (hired 2015).
- **Data with sizes:** `03_data.md` (TAQA 20,148 questions → 9,862 / 918 / 8,750; famous events 124 series, test 915 pairs).
- **Methods:** `04_methods.md`.
- **Evaluation (numerical, automatic):** leak rate, year-Y accuracy, abstain rate; guardrails TriviaQA / NQ / SimpleQA
  (`05_evaluation.md`). Qualitative: hand audit of leaks.
- **Baselines:** base model with the "As of" prompt; four prompt methods (strict instruction, 3-shot temporal demos, and
  self-check and timeline-first as multi-step prompts expected to fail), all implemented by us; DatedGPT models as a no-leak reference (downloaded, arXiv 2603.11838). Trained methods: LoRA SFT +
  replay and year-swapped DPO.
- **Compute:** measured 9.5 GPU-hours so far on a local RTX 3090 Ti; remaining plan (two more models, QLoRA on a 27B model,
  DatedGPT reference) is an estimate of roughly 10-15 GPU-hours more — an estimate, not a measurement. Compare with the GCP
  credits the course allocates (amount not recorded here).
- **Results so far (optional, strengthens feasibility):** `06_results.md`.

## Candidate team split (owner to decide)
1. Data and evaluation: datasets, answer classifier, guardrails, DatedGPT reference, statistics.
2. Trained methods: SFT with replay, DPO, learned tokens, QLoRA on a larger model.
3. Models and inference methods: model serving, prompt baselines, results tables and figures.
