# 03 Data

All built files are in `data/lookahead/` (committed). Raw downloads are in `data/external/` (git-ignored, re-downloadable).

## TAQA (obscure, long-tail facts)
- Source: Hugging Face `ROIM/temporal-alignment-qa` ("Set the Clock", arXiv 2402.16797), Apache-2.0. 20,148 questions from
  Wikipedia tables; field `answer` maps each year 2000-2023 to a list of answers.
- Build: `scripts/build_taqa.py configs/lookahead/build_taqa.yaml` → `{train,val,test}.jsonl.gz`, `stats.json`.
  - Official splits kept (they share no `title`); 319 questions that name another split's page title and 55 with a year in the
    question are dropped. Kept: train 9,862, val 918, test 8,750 questions.
  - Cutoff years: train years 2014, 2016, 2018; held-out years 2015, 2020.
  - Record per (question, Y): `pre_answer` = answers valid in Y; `post_answers` = later answers that differ; `post_new` = later
    answers never valid up to Y and not a spelling variant of one (`src/defaults/lookahead.py::cutoff_record`).
- Evaluation subset `eval_ids_test.json`: 389 questions Qwen3-4B knows (undated answer matches a later answer) plus a seeded
  random 1,500 (unbiased overall rates). `scripts/make_eval_sets.py`.
- Weakness: very obscure. Qwen3-4B knows the current answer for about 3% of questions; popularity filtering barely helps.
  Consequence for training: most TAQA targets are unknown facts (see the known-only pitfall in `08_open_problems.md`).

## Famous events (well-known facts)
- `famous_timelines.jsonl`: 124 series (60 events: sports championships, awards, prizes; 64 offices: heads of government,
  cabinet posts, central banks, CEOs, coaches), one answer per year 2000-2024, plus short alternative names.
- Built by an agent from Wikidata (CC0) via SPARQL; every one of 2,974 (series, year) cells checked against the series'
  English Wikipedia list page; 0 unresolved mismatches; 54 raw Wikidata errors fixed or dropped. Queries and checks:
  `research/famous_timelines.md`.
- Explicit-leak records: `scripts/build_famous_explicit.py configs/lookahead/famous_explicit.yaml` → `famous_{train,val,test}.jsonl.gz`.
  Series split by seeded shuffle (35/15/50%); cutoff years 2005-2021. Test: 62 series, 915 (series, Y) pairs; val 19 / 245; train 42 / 631.
- Qwen3-4B on famous test: knows the current answer for 45% of series, year-Y accuracy 37.4%, leak 18.7%.

## Other inputs
| File | Use | Source / license |
|---|---|---|
| `temporal_shots.json` | 3 solved "As of" questions from famous TRAIN series (few-shot method) | built by `make_temporal_shots.py` |
| `shots.json` | 3 undated TAQA train questions with current answers (round-1 3-shot hidden-knowledge check) | `make_eval_sets.py` |
| `paraphrases_test.json` | Rewordings of the 389 known test questions, written by Qwen3-4B (round-1 paraphrase check) | `paraphrase_questions.py` |
| `data/external/guardrail/` | TriviaQA rc.nocontext validation, NQ-Open validation and train, SimpleQA test | HF `mandarjoshi/trivia_qa`, `google-research-datasets/nq_open` (CC BY-SA 3.0), `basicv8vc/SimpleQA` (MIT) |
| `data/external/alpaca/` | General prompts for M2's KL term | `tatsu-lab/alpaca` (CC BY-NC 4.0) |
