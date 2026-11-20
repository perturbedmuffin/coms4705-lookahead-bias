# 03 Data (`data/lookahead/`)

| Set | Source | Size | Use |
|---|---|---|---|
| TAQA | HF `ROIM/temporal-alignment-qa` (Apache-2.0) | 9,862 / 918 / 8,750 questions | test: 389 known + 1,500 random |
| Famous events | Wikidata, checked vs Wikipedia (CC0) | 124 series, 2000–2024 | test: 62 series, 915 pairs |
| Training pairs | `make_train_pairs.py` | per model (`trainpairs_<model>.json`) | known-only, no 2015/2020 |
| Guardrails | TriviaQA, NQ-Open, SimpleQA | 1,000 each | general knowledge |

- Cutoff years: TAQA 2014–2020; famous 2005–2021. Held out: 2015, 2020.
- TAQA scored set: 1,808 questions (1,809 minus id 18351, which is a famous TRAIN question). 123 of 124 famous series have a usable cutoff.
- Label spot-check (`results/lookahead_label_check.md`): famous 0/40 wrong; TAQA 3/30 wrong (11 undecidable). Year-end snapshots miss short tenures, so leak rates are lower bounds.
- Build: `build_taqa.py`, `build_famous_explicit.py`, `make_temporal_shots.py`. Raw downloads: `data/external/` (git-ignored).
