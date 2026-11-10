# 02 Decisions (newest first)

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
