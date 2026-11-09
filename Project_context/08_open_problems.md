# 08 Open problems and next steps

## IMPORTANT: the known-only pitfall (read before changing or reporting the trained methods)
- What: SFT + replay and DPO train on all TAQA train pairs plus famous-event train pairs. On TAQA the base model knows the
  year-Y answer for about 3% of questions, so most targets are facts it never knew. Training then teaches two things at
  once: "answer with the year-Y fact" (wanted) and "memorize unknown facts" (unwanted; may increase made-up answers).
- Why it matters: gains of the trained methods cannot be attributed cleanly to date-conditional answering, and their
  hallucination behaviour on unseen questions is unmeasured.
- Fix (preferred, untested): train on **famous events + known-only TAQA** pairs, where the base model (a) answers the plain
  history question "Who was X in December Y?" correctly and (b) gives a later answer when asked undated. Needs one extra
  base-model run on the training questions (history prompt). Also grow the famous-events set (only 42 train series, 631 pairs).
- Test that settles it: same recipe on Qwen3-8B with three training sets: current (famous + all TAQA), famous only,
  famous + known-only TAQA; compare leak, year-Y accuracy and guardrails. About 0.3 GPU-hours per training run plus evaluation.
- TAQA stays useful for evaluation (leak among known pairs).

## Next steps (in order)
1. Run the round-3 grid on Qwen3.8-27B and Gemma 4 31B; run Qwen3.6-35B-A3B through a local vLLM server (offline load fails).
2. DatedGPT no-leak reference: matched-year models on year-Y questions, datedgpt-2024 on the same questions (configs ready).
3. QLoRA (needs `bitsandbytes`) of the best trained recipe on Qwen3.8-27B, fallback Qwen3.5-9B; same benchmarks.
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
