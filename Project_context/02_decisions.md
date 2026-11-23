# 02 Decisions (newest first)

- 11-23 Final-report experiments = the milestone's Future Work only, no new prompting or training methods (owner). GRPO variants on 4B, 3 seeds each: no mode separation (leak -1, correct +1); graded reward (leak -1 < wrong -1/3 < abstain +1/3 < correct +1); 2 epochs of the round-3 reward. Supplied change year: a note naming the base model's own undated (leaked) answer, with its start year or without it (name-only control). Second probe wording; HF bf16 base runs; exact-match guardrails. Configs `scripts/make_final_configs.py`, report `results/lookahead_final.md`. *Ruling made while owner away.*
- 11-22 Implicit hindsight dropped for good (owner); the milestone says so under "Changes since the proposal".
- 11-19 Final-report follow-ups (configs in `configs/lookahead/followup/`, report `results/lookahead_followups.md`): (1) strict prompt on every trained 4B/8B adapter, 3 seeds; (2) change-year probe on base 4B/8B: for each later answer, ask the year it first became the answer; a known pair is `knows_after` if the stated year of the answer the model would leak is > Y; baseline leak split by it (Fisher + question-bootstrap CI); (3) reworded dates `indec` ("In December Y, q"), `dateis` ("The date is December 31, Y. q"), `suffix` ("q Give the answer for December Y.") on base + seed-0 adapters, paired McNemar vs the same method's "As of" run. *Ruling made while owner away.*
- 11-19 `scripts/error_analysis.py` applies the same train/test exclusion as the report (its rates now equal summary.json for all 64 runs); milestone Fig. 2c shows a 5-log moving average (each log is only 64 samples). *Ruling made while owner away.*
- 11-19 TAQA test id 18351 (= famous TRAIN "Who is the current Prime Minister of New Zealand?") is not scored: `report_lookahead.py` drops any test question found in a trainpairs file. TAQA moves <= 0.34 points; famous unchanged. *Ruling made while owner away.*
- 11-19 GRPO lr 1e-5 -> 5e-5 (decided from training diagnostics: KL ~0.02, sampled leak 7.9% -> 6.8%). The lr 1e-5 seed-0 run is kept in `results/lookahead_grpo_lr1e5_pilot/` (TAQA known leak 49.3 -> 46.3 train yrs; guardrails pass). Queue paused 17:30 at the owner's request (GPU needed); restarted 18:18, finished 20:55. *Ruling made while owner away.*
- 11-19 GRPO pilot (Qwen3-4B): TEMPO-style mode-separated group reward; "both" counts as leak; G=8, T=1, KL 0.04, 224 steps; same known-only SFT pairs. *Ruling made while owner away.*
- 11-19 Milestone: table + figure on their own page after the text (2-page text limit excludes figures); every number generated from `results/`.

- 11-10 Guardrail pass stays "contains" ≤ 2-point drop; a pass where exact match drops > 2 is flagged yes* (long answers inflate "contains": 27B timeline-first 41 words vs 2). *Ruling made while owner away.*

- 11-09 Qwen3.8-27B (time limits): DPO capped at 1,600 pairs (~200 steps); timeline-first guardrail run last, if time allows.
- 11-09 DPO pairs use every valid year pair (nearest-only gave 30 steps, no learning). *Ruling made while owner away.*
- 11-08 Methods: strict, 3-shot, self-check, timeline-first, SFT, DPO. Persona variants dropped (no gain).
- 11-08 Self-check and timeline-first kept as negative results.
- 11-08 Train only on known facts: famous TRAIN series + TAQA pairs the model already answers (known-only filter).
- 11-08 2015 and 2020 never trained on; reported separately.
- 11-08 Recent-date control ("As of Dec 2024"; TAQA 2023) for every method.
- 11-08 DPO main variant = year-swapped pairs (must read the date).
- 11-08 Qwen3.6-35B and gpt-oss-20b dropped (load failures; reasoning can't be turned off).
- 11-08 Large models through HF 4-bit (vLLM 4-bit load fails on this machine).
- 11-08 DatedGPT = no-leak reference (leak floor 0.5%).
- 11-08 Famous-events dataset added (TAQA too obscure: ~4% known).
- 11-08 Implicit hindsight dropped for now; its code deleted.
- 11-08 No backwards compatibility: delete killed work.
- 11-07 Leak = answer first valid after Y (not repeat winners or spellings).
- 11-07 Splits by entity (TAQA) and by series (famous).
- 11-07 Pivot from the earlier project (kept at git tag `default-distributions-v1`).
