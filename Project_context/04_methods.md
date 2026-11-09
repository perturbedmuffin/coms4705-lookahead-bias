# 04 Methods for reducing explicit leaks

Research behind the choices: `research/explicit_methods.md` (ranked literature review with recipes and sources).
All prompts use the model's chat template with thinking off (`lm.chat_text`); answers are greedy, at most 32 tokens unless stated.

## Inference-only (base model; work on any model, including 4-bit models in vLLM)
Defined in `src/defaults/lookahead.py`, selected by the `prompt` / `shots_file` config keys of `scripts/measure_lookahead.py`
and `scripts/guardrail_lookahead.py`; grid written by `scripts/make_round3_configs.py`.

| Name in results | Recipe |
|---|---|
| "As of" prompt (baseline) | `As of December Y, <question> Answer with only the answer, in a few words.` |
| strict instruction | Prefix: `Use only information available before January 1, Y+1.` |
| 3-shot temporal demos | Three solved "As of" questions from famous TRAIN series, whose year-Y answers differ from today's (`temporal_shots.json`) |
| self-check (2 passes, negative result) | Answer, then a second prompt shows the draft, asks whether it was already correct as of December Y, and asks for the year-Y answer |
| timeline first (multi-step, negative result) | Ask for the answers over the years with their years, then the year-Y answer on a final `Answer:` line (step-back prompting, arXiv 2310.06117); up to 256 tokens; scored on the parsed final answer |

## Trained (weights change; HF backend)
**Data (design v2, `scripts/make_train_pairs.py` → `data/lookahead/trainpairs_<model>.json`):** famous-event TRAIN series
(cutoffs 2005-2021 except 2015 and 2020) + TAQA train pairs (cutoffs 2014, 2016, 2018) whose year-Y answer the base model
already states under the "As of", strict or persona prompt. Test series and entities are disjoint; 2015 and 2020 are never trained on.
**Year-swapped DPO pairs:** for one question and every two kept training years Y1 < Y2 with answers A and B (B new after Y1,
A no longer valid at Y2): at Y1 prefer A over B, at Y2 prefer B over A, so the model must read the date. (Nearest-year-only
pairs left DPO untrained; see `02_decisions.md`, 2026-11-09.)
**What training does and does not do:** a small LoRA adapter learns date-conditional answering ("As of Y" → the year-Y
fact). It does not remove later knowledge or recreate an earlier-cutoff model (undated answers and the hidden-knowledge checks
show later knowledge remains); DatedGPT is the earlier-cutoff reference.

| Name | Model | Recipe | Code / config |
|---|---|---|---|
| LoRA SFT + replay | Qwen3-4B, Qwen3-8B (Qwen3.8-27B as QLoRA) | LoRA r16 (all linear), 1 epoch, lr 1e-4, on the v2 SFT pairs (year-Y answer as target) plus 2,000 NQ-Open train questions answered by the base model itself (replay / context distillation, arXiv 2209.15189). | `scripts/train_explicit.py`, `configs/lookahead/r3/train_<model>_sft.yaml` (written by `make_round3_configs.py`) |
| Year-swapped DPO + SFT term (main DPO) | same | TRL DPO (beta 0.1) + SFT loss weight 0.2 (`loss_type=["sigmoid","sft"]`), lr 2e-5, on the v2 year-swapped pairs (Qwen3-4B: 960 pairs). | same script, `train_<model>_dpo.yaml` |
| M3 LoRA SFT (round 1) | Qwen3-4B | LoRA r16, 1 epoch, 28,122 TAQA train pairs, target = year-Y answer, no replay | `scripts/train_lora_sft.py` |
| M1 steering (round 1) | Qwen3-4B | Difference-of-means residual vector (year-Y answer minus later answer) from 1,000 train pairs; added at layer 27, alpha 0.25 x mean residual norm; chosen on val by a fixed rule | `scripts/steer_vector.py`, `src/defaults/interventions.py::Steering` |
| M2 learned tokens (round 1) | Qwen3-4B | One trainable `<as-of-Y>` input embedding per train year on a frozen model (neologism learning); loss = preference (year-Y over later) + 0.1 NLL + KL to base on general prompts; v2 caps the vector norm at 1.35 | `scripts/train_asof_token.py`, `interventions.py::AsOfTokens` |

## Planned
- QLoRA on Qwen3.8-27B (fallback Qwen3.5-9B) with the best trained recipe.
- Optional, not planned: combining a trained model with the strict prompt.
