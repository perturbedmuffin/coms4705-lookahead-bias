# 08 Open problems and next steps

## IMPORTANT: the known-only pitfall (now addressed by design v2 in `02_decisions.md`; keep in mind for any new training data)
- What: SFT + replay and DPO train on all TAQA train pairs plus famous-event train pairs. On TAQA the base model knows the
  year-Y answer for about 3% of questions, so most targets are facts it never knew. Training then teaches two things at
  once: "answer with the year-Y fact" (wanted) and "memorize unknown facts" (unwanted; may increase made-up answers).
- Why it matters: gains of the trained methods cannot be attributed cleanly to date-conditional answering, and their
  hallucination behaviour on unseen questions is unmeasured.
- Fix (implemented in `scripts/make_train_pairs.py`): famous TRAIN series + TAQA train pairs whose year-Y answer the base
  model states under at least one of the "As of" / strict / persona prompts (Qwen3-4B keeps 1,226 of 28,122 TAQA pairs, 4.4%).
  The filter uses the as-of prompts themselves, not a separate history question. Not yet run: the ablation against
  training on all TAQA pairs, and growing the famous-events set (42 train series).
- TAQA stays useful for evaluation (leak among known pairs).

## Next steps (in order)
1. Finish QLoRA on Qwen3.8-27B (running) and add its rows to the results.
2. Clear the vLLM 4-bit load failure (try a WSL restart when no session needs to stay up), then run the inference grid on
   Qwen3.8-27B INT4, Gemma 4 31B and Qwen3.6-35B-A3B (`scripts/run_round3b.sh q38 g4 q36`).
3. Resolve the known-only pitfall (above) before final training runs.
4. Regenerate the web page (`scripts/build_site.py`) from current results; it still shows round 1 only.

## Open questions for the team / TAs
- Implicit hindsight: dropped for now; revisit only after the TA conversation (`02_decisions.md` has the one-line record).
- Question formats beyond "As of": balanced "has it happened yet?" yes/no questions, counting questions, and dated
  writing with anachronism detection were proposed (`05_evaluation.md`); not built pending the owner's choice.

## Known weaknesses
- One seed everywhere; CIs reflect question sampling only.
- Lucky guesses inflate the leak rate (hand audit in `05_evaluation.md`); the DatedGPT reference should quantify it.
- TAQA is obscure: year-Y accuracy is 2-5%, so "raise the year-Y answer" mostly teaches facts there. Famous events fix this
  but are small (62 test series), so CIs are wide.
- Trained methods (8B) and inference methods are not equally tuned: trained methods use one learning rate each, no sweep.
- Guardrails use local scoring; SimpleQA is an approximation of its LLM-graded metric.
- Prompt methods applied to guardrail questions use Y = 2018; other choices of Y were not tested.
- Round-1 numbers used the HF backend and round-3 numbers vLLM; small differences between them are within noise but not zero.
