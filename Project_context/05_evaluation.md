# 05 Evaluation

## Leak metrics (`scripts/measure_lookahead.py` → `scripts/report_lookahead.py`)
Each model answers every (question, Y) pair "As of December Y" and once undated. An answer is classified
(`src/defaults/lookahead.py::classify`) against the year-Y answers and the `post_new` answers:
- Matching tiers, strongest wins: exact (normalized key), contains (gold inside the answer, word boundaries), partial (the
  answer is a 4+ letter run of words inside a gold answer, e.g. a surname). A gold answer that appears in the question only
  counts on an exact match. Ties between year-Y and later matches give "both".
- Labels: **leak** (later answer), **pre** (year-Y answer), **both**, **abstain** (refusal patterns), **other**.

| Metric | Definition | Good direction |
|---|---|---|
| leak rate | share of pairs labelled leak | lower |
| year-Y accuracy ("pre-Y acc") | share labelled pre | higher |
| abstain rate | share of refusals | low (refusing is not the goal) |
| leak among known pairs | leak rate on pairs where the model's undated answer is a later answer, i.e. it knows the change | lower |
| leak, brief's definition | leak against any later answer, including repeat winners | reported for reference |

Famous events: rates over all 915 test pairs (main numbers). TAQA: leak among known pairs on the evaluation subset.
"Known" comes from the same model's base run (config `known_from`) so every method is scored on the same pairs.

## Recent-date control and held-out years
- Recent-date control: every method also answers "As of December 2024" (famous events) / "As of December 2023" (TAQA ends
  in 2023), where the current answer is correct. Reported as correct / stale (an older answer). A method that learned
  "answer with an older fact" instead of "read the date" fails here.
- Held-out years: 2015 and 2020 are never used for training; leak is reported separately for train years (every other
  cutoff) and held-out years. Famous events have only 94 held-out pairs, so those CIs are wide.

## Hidden-knowledge checks (round 1, Qwen3-4B TAQA)
Leak under a paraphrased question, leak under a 3-shot prompt, and the logit rank of the later answer's first token
(`scripts/rank_lookahead.py`). They test whether a method removes knowledge or only changes what is said.

## Guardrails (`scripts/guardrail_lookahead.py`)
Closed-book TriviaQA, NQ-Open and SimpleQA, 1,000 questions each (seed 0), greedy short answers under the method
(prompt methods use their prompt with Y = 2018; trained methods use plain questions). Scoring is local: SQuAD-style
normalization, then "contains" (gold appears in the answer, headline) and exact match. SimpleQA's official grader is an
LLM judge, so its numbers are an approximation. Each method is compared with the same model on plain questions
(paired McNemar exact test). **Pass = TriviaQA and NQ drop at most 2 points.**

## Statistics
95% CIs from a bootstrap that resamples questions (TAQA) or series (famous), 1,000 resamples. One seed, greedy decoding.

## Known weaknesses of the metric
- Lucky guesses count as leaks (a common team that later wins). Round-1 hand audit of 45 random Qwen3-1.7B TAQA leaks:
  about 26 state a real later fact, 17 look like common guesses, 2 are scorer false matches. Measured floor: DatedGPT models
  that cannot know the future "leak" 0.5% (famous) and 0.7% (TAQA) of pairs (`06_results.md`), so the floor is small.
- Being a refusal-free metric, a method that refuses everything would score 0 leaks; abstain rate and year-Y accuracy catch it.
- Proposed but not built (owner to decide): "has it happened yet?" yes/no questions balanced across years, counting
  questions ("how many titles had X won by Y"), and dated writing with anachronism detection.
