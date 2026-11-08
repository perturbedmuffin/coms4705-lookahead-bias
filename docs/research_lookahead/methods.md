# Methods that could reduce implicit hindsight (look-ahead bias)
_Research date: 2026-11-08. Read-only: nothing was downloaded or run. "Verified" means I opened the arXiv abstract or HTML page, the GitHub repo page, or the HF API entry. Compute figures are my estimates for one RTX 3090 unless a paper is cited for them._

## 0. Two facts that shape the ranking
- **E2 has to be measured on a model that shows the trigger.** On this machine HindsightBench E2 is null for Qwen3-4B and Qwen3.5-4B (RESULTS_lookahead.md). The smallest model with a trigger is Qwen3.6-27B (E2 +17.2 pp under AWQ-INT4, per the repo rows noted in RESULTS_lookahead.md). Any test of a method on E2 therefore needs Qwen3.6-27B-AWQ (about 15-17 GB, unverified) or a new implicit test that 4B/8B models fail.
- **Prompting is a known dead end for implicit knowledge.** Li et al. 2026b (arXiv 2601.13717) report that cutoff instructions leave a 52% gap against true ignorance, and that CoT does not help even when traces mention no future events. Gao et al. 2025 (2510.02340) find prompted cutoffs work on direct questions but fail on causally related ones. Lopez-Lira et al. (2504.14765) find that both instructions and masking fail. This matches our own M0 result.

HindsightBench (2607.18867 v2, verified) names only three mitigation families: chronologically consistent pretraining (He et al. 2025a/b, Yan et al. 2026), counterfactual-anchored decoding (Li et al. 2026a, which is **FinCAD**, 2605.24564), and forget/retain logit adjustment (Merchant and Levy 2025, 2512.06607). It evaluates none of them.

## 1. Ranked shortlist for our setting

### #1 Counterfactual-anchored decoding with a memory prior (FinCAD / CAD)
- **Idea.** Run the model twice: once on the real prompt, once on a "recall from memory" prompt that has the entity and date but no data. Then decode from `(1+a)*logits(ctx) - a*logits(prior)`. The part of the prediction explained by memory alone is subtracted.
- **Source.** Li, Wang, Ma, "Summoning the Oracle to Slay It", arXiv 2605.24564 (EMNLP 2026), verified. It builds on CAD, Shi et al. 2023, 2305.14739.
- **Code.** https://github.com/waylonli/FinCAD (verified: MIT, 55 commits, `fincad` CLI, Python API, quick start on Qwen2.5-7B-Instruct). Prompt discovery uses DSPy MIPROv2. Profiles ship for Phi-4-14B, Qwen2.5-14B, Llama-3.1-8B, Starling-7B and DeepSeek-7B.
- **Why it fits E2.** HindsightBench's D arm differs from the M arm only by the date string. A prior built from "date and context only" (HindsightBench already has an outcome-recall/LAP probe prompt we can reuse) is a direct estimate of the date-triggered component. Subtracting it targets E2 itself.
- **Reported results.** In-sample return correction up to -67.1%. Out-of-sample 2025 returns stay near baseline for the three larger models. General benchmarks are largely intact. On 11 models, the in-sample/out-of-sample Spearman correlation rises from 0.779 to 0.846. The authors say "only partially mitigates", the normalisation is transductive (it uses post-cutoff confidence), and testing used one seed.
- **3090 cost.** No training. Each token costs 2 forward passes. For HindsightBench we can generate normally with vLLM and apply CAD only when scoring the final direction field: 2 scoring passes per node and arm. Estimate 1-3 GPU-h for the reduced tier on Qwen3.6-27B-AWQ, and under 1 h on 7-8B. FinCAD's adaptive alpha needs per-entity calibration (12 dated probes). On a macro panel with a single "entity", use a fixed alpha sweep instead.
- **What we need.** Logit access (we have it). A prior prompt. An alpha sweep chosen on dev dates. The 27B model to see any E2.
- **Honest estimate: the best chance of moving E2.** It removes whatever the prior prompt can elicit, by design, so it is the method most likely to cut the date-trigger gap. It cannot remove memory that the prior prompt fails to elicit (the authors' own caveat). With a large alpha it can over-correct and push the model toward the opposite of what actually happened. Check that the corrected gap does not go negative on post-cutoff placebo dates (P1).

### #2 Divergence decoding with chronological model pairs as forget/retain experts (Merchant and Levy 2025 + DatedGPT/ChronoGPT)
- **Idea.** Product of experts, `l = l_base + a*(l_retain - l_forget)`. The retain and forget models are small models with and without the post-Y knowledge. The paper also has a rank variant that bans the top-k divergent tokens.
- **Source.** Merchant and Levy, "A Fast and Effective Solution to the Problem of Look-ahead Bias in LLMs", arXiv 2512.06607 (NeurIPS 2025 GenAI-in-Finance workshop), verified. Related methods: ULD (Ji et al. 2024, 2406.08607, code https://github.com/UCSB-NLP-Chang/ULD) and proxy-tuning (Liu et al. 2024, 2401.08565, code https://github.com/alisawuffles/proxy-tuning).
- **Code.** https://github.com/fin-ai-lab/fast-effective-solution-to-lab (verified to exist: folders Airlines/MA/MMLU/OpenUnlearningDD, 1 commit, no visible README or license).
- **Our twist, not in the paper.** Rather than fine-tuning forget/retain models ourselves, use released vintages that differ only in data year: `datedgpt/datedgpt-{Y}-instruct` as retain and `datedgpt-2024-instruct` as forget, or the ChronoGPT equivalents. This pair encodes every post-Y difference the small model learned, including facts nobody listed. That is the property our M1-M3 lacked: no forget set to enumerate, and coverage of unseen entities.
- **Caveat: tokenizers.** The method combines logits token by token. The paper picked Sheared-LLaMA because it shares the base model's tokenizer. DatedGPT uses a 32k SentencePiece vocabulary (Llama-style) and ChronoGPT uses GPT-2's, so neither matches Qwen. We would combine at the answer level: sum label log-probs over the bearish/bullish (or MC) options from each model. HindsightBench outputs a JSON stance, so we can rescore only that field.
- **Reported results.** On the time-scoped airline test (forget = 2014-16 reports, retain = 2022-24), the paper says "DD successfully reduces this bias", with no numbers in the text. MMLU 77.94 -> 77.58 at alpha=2 on Gemma-3-27B with Gemma-3-4B experts. The authors flag sensitivity to instruction tuning and assume the difference is linear in logits.
- **3090 cost.** Two 1.3B bf16 models (about 2.7 GB each) plus the base. Qwen3.6-27B-AWQ plus both experts is about 22 GB, which is tight but plausible for short prompts. With Qwen3-8B there is plenty of room. Scoring only: under 2 GPU-h.
- **Honest estimate: medium-low, but the most interesting result if it works.** Principled and training-free, and the only option that targets unknown future knowledge. The risk is that 1.3B models know little about macro outcomes, so `l_retain - l_forget` is mostly noise on HindsightBench. It might work better on TAQA-style entity questions.

### #3 Date-invariance consistency training (BCT-style LoRA)
- **Idea.** Treat the date as a "biasing feature". Train a LoRA so that the output distribution with the true date matches the distribution on the masked prompt, or the average over shifted dates (the W arm). Loss: KL(p(y | data, date) || stopgrad p(y | data, masked)).
- **Source.** Chua et al., "Bias-Augmented Consistency Training", arXiv 2403.05518, verified. Training on one bias cut biased reasoning on held-out biases by 37% on average (GPT-3.5). No code link on the abs page. TRL plus our existing LoRA scripts are enough.
- **Why it fits.** It optimises the E2 quantity directly and needs no list of future facts. It works on decisions, not answers. It is close to our M3 pipeline, but the target is self-consistency rather than a gold pre-Y answer, which sidesteps the "pre-Y accuracy is 2-4%" problem.
- **3090 cost.** LoRA r=16 on Qwen3-8B bf16, or QLoRA on the 27B: 1-4 GPU-h for a few thousand synthetic (data, date) pairs.
- **What we need.** A training panel disjoint from HindsightBench's 258 nodes, for example other FRED series or TAQA forecasts recast as decisions with masked/dated pairs. Without it, the method fits the eval template.
- **Honest estimate: likely reduces E2 in-distribution. Unknown whether it changes knowledge or just teaches the model to ignore the date string.** It does not touch hindsight triggered by data the model recognises (the R arm and E3). Report E3 and P1 alongside E2.

### #4 Chronologically consistent models: ChronoGPT-Instruct and DatedGPT (as the honest reference, and as experts for #2)
- **Idea.** Pretrain only on text available before Y, so no hindsight can exist.
- **Sources (all verified).**
  - He, Lv, Manela, Wu, arXiv 2502.21206 (ChronoBERT/ChronoGPT) and arXiv 2510.11677 (instruction tuning).
  - Yan, Tang, Gao, Jiang, Lu, "DatedGPT", arXiv 2603.11838.
  - Drinkall et al., "Time Machine GPT", arXiv 2404.18543.
- **Weights (HF API checked 2026-11-08).**
  - `manelalab/chrono-gpt-v1-{1999..2024}1231`, `chrono-gpt-instruct-v1-*` and `chrono-bert-v1-*`: 26 vintages each. MIT, `gated: false`. Instruct models are about 1.55B, 52 layers, 1,792-token context, GPT-2 tokenizer. They ship as `pytorch_model.bin` plus a custom `ChronoGPT_instruct.py`, so they do not load with plain `AutoModel`. SFT data: `manelalab/ChronoInstruct-SFT`.
  - `datedgpt/datedgpt-{2013..2024}-{base,instruct}`: `gated: false`, 1,345,423,360 params, BF16, LlamaForCausalLM, 2,048-token context, standard transformers or vLLM loading. **No license field on the API or the card.** Created 2026-07-13. Pretraining is about 100B tokens of FineWeb-Edu filtered by crawl year. Instruction data was screened for time-sensitive content by Llama-3.3-70B, so some leakage through the teacher is possible.
  - `Ti-Ma/TiMaGPT2-{2011..2022}`: about 117M params, GPT-2 small. Too weak to be useful.
  - No time-sliced model above about 1.6B exists that I could find.
- **3090 cost.** Inference only, minutes per run.
- **Honest estimate: zero hindsight by construction, but too weak to be "the method".** Their best use is as the **true-ignorance reference** that Li et al. 2026b use: an implicit-hindsight test where Qwen's advantage over a same-date chrono model is the hindsight measure. They also serve as the experts in #2.

### #5 SAE feature steering of "time-awareness" (Merchant and Levy 2026)
- **Idea.** Find SAE features that separate time-aware answers (picking the market favourite) from look-ahead answers (picking the realised outcome), then clamp them during generation.
- **Source.** "Forecasting With LLMs: Improved Generalization Through Feature Steering", arXiv 2606.27199, verified.
  - Models: Gemma-3-27B with Gemma Scope 2, and Qwen3.5-27B with "Qwen Scope".
  - Only one Gemma feature (L40 24283, "by and before") worked causally. Steering the "look-ahead-bias" features had **no** effect.
  - Measured on M&A target choice, which is a decision-level (implicit) metric. Examples: 5/8 -> 2/8 and 7/8 -> 3/8 generations naming the realised target.
  - No code link. No aggregate effect size in the text.
- **Weights.** `google/gemma-scope-2-{270m,1b,4b,12b,27b}-{pt,it}` exist; 12b-it is `gated: false`, cc-by-4.0, SAELens format. I could not find a Qwen3.5-27B SAE repo on HF (unverified).
- **3090 cost.** Gemma-3-4B-it in bf16, or 12B/27B in 4-bit, plus one SAE layer: 2-6 GPU-h, including the feature search.
- **Honest estimate: medium-low.** It is a cleaner version of our M1 steering vector, and the paper reports decision-level effects. But only one feature worked, there is no code, and whether Gemma-3 shows an E2 trigger is unknown. Run it only if Gemma-3 triggers.

## 2. Full table

| Method | Citation (arXiv) | Code | 3090 cost (est.) | Needs from us | Implicit hindsight? (honest) |
|---|---|---|---|---|---|
| FinCAD / CAD with memory prior | Li et al. 2026a, 2605.24564; Shi et al. 2023, 2305.14739 | github.com/waylonli/FinCAD (MIT) | 0 train; 2x inference; 1-3 h on 27B-AWQ | prior prompt, alpha sweep, 27B model | **Best bet for E2.** Partial by the authors' own account |
| Divergence decoding (forget/retain PoE) | Merchant & Levy 2025, 2512.06607 | github.com/fin-ai-lab/fast-effective-solution-to-lab (1 commit) | <2 h scoring with released vintages | answer-level combination (tokenizer mismatch) | Targets unknown facts. Small experts may be noise |
| ULD (logit-difference unlearning) | Ji et al. 2024, 2406.08607 | github.com/UCSB-NLP-Chang/ULD | assistant LoRA 1-2 h + 2x inference | forget corpus, same-tokenizer assistant | Only as good as the forget corpus. Explicit-leaning |
| Proxy-tuning toward "pre-Y" | Liu et al. 2024, 2401.08565 | github.com/alisawuffles/proxy-tuning | small-model SFT ~1 h | same-vocab small pair | Same caveats as DD |
| Date-invariance consistency training | Chua et al. 2024 (BCT), 2403.05518 | none linked; TRL | LoRA 1-4 h | disjoint dated/masked training panel | Likely cuts E2. May only teach "ignore the date"; E3 untouched |
| Date-marginalisation / prompt ensemble | our idea, by analogy with HindsightBench's W and M arms | none | inference x K dates | K shifted dates per node | Removes the date channel by construction (E2 goes to 0 trivially). Leaves data-recognition hindsight. A floor/baseline, not a method |
| Chrono-consistent LMs | He et al. 2025a/b, 2502.21206, 2510.11677; Yan et al. 2026, 2603.11838; Drinkall et al. 2024, 2404.18543 | HF manelalab/* (MIT), datedgpt/* (license unstated), Ti-Ma/* | inference only | loaders (ChronoGPT custom code) | None by construction. Too weak; use as reference |
| SAE time-awareness steering | Merchant & Levy 2026, 2606.27199 | no code; Gemma Scope 2 on HF | 2-6 h | Gemma-3 + SAELens; contrast set | Decision-level effect reported; one feature; fragile |
| Diff-of-means / CAA steering | (our M1) | ours | done | - | Our data: 3-17 pt explicit drop; knowledge returns |
| Recall-based prompting (Self-Recall + Question-Recall) | Asai et al. 2026, 2606.05804 | none linked | <0.5 h | prompts | Reports gains on counterfactual questions. Prompts cannot remove knowledge (2601.13717). Cheap baseline |
| Prompted cutoff | Gao et al. 2025, 2510.02340 | github.com/gxx27/time_unlearn | <0.5 h | - | Fails on causally related knowledge (their finding). Our M0 |
| Entity/date masking (anonymisation) | Glasserman & Lin 2023, 2309.17322; Lopez-Lira et al. 2025, 2504.14765 | - | <0.5 h | masking rules | 2309.17322: anonymised headlines do better in-sample. 2504.14765: LLMs reconstruct the entity and date, so masking fails. HindsightBench's M arm already does this |
| Gradient ascent / GradDiff / NPO / SimNPO / RMU | NPO 2404.05868; RMU in WMDP 2403.03218 | github.com/locuslab/open-unlearning (MIT, 14 methods incl. NPO, SimNPO, RMU, GradDiff) | LoRA/full on 4-8B: 1-3 h | enumerated forget set of post-Y facts | **Unlikely.** Needs future facts listed. Deeb & Roger 2410.08827: fine-tuning on accessible facts recovers 88% of pre-unlearning accuracy. Łucki et al. 2409.18025: 10 unrelated examples recover RMU-removed capability. No evidence of transfer to unseen entities |
| Knowledge editing (ROME/MEMIT, EasyEdit) | RippleEdits, Cohen et al. 2023, 2307.12976 | EasyEdit (not opened) | minutes per edit | per-fact edits | **No.** Edits do not propagate to related facts (2307.12976). Per-fact, explicit only |
| Temporal alignment fine-tuning to year Y | Zhao et al. 2024, 2402.16797 | github.com/yizhongw/llm-temporal-alignment | LoRA 1-2 h | year-tagged QA (TAQA) | Same idea as our M3. Explicit answers only |
| Contrastive decoding (expert minus amateur) | Li et al. 2022, 2210.15097 | not linked | 2x inference | an amateur that "lacks post-Y knowledge" | Generic CD does not target time. With a chrono amateur it becomes #2 |

Diagnostics worth reusing, not mitigations:
- LAP regression test, Gao, Jiang, Yan, 2512.23847.
- Hindcast prediction-market replay, 2607.14051 (abs not opened).

## 3. Suggested order of work
1. Get an E2-positive model: Qwen3.6-27B-AWQ, about 16 GB, user decision pending. Otherwise build an implicit test where Qwen3-8B beats a same-date DatedGPT/ChronoGPT model on resolved pre-2024 forecasts.
2. Run #1 (CAD with HindsightBench's recall probe as prior) and the date-marginalisation baseline. Inference only, about 3 h.
3. Run #2 with DatedGPT vintage pairs, rescoring the answer field only. About 2 h.
4. If 2-3 move E2 without breaking P1, try #3 (BCT LoRA) as an amortised version. About 4 h.
Success criterion for each step: E2 (with the bootstrap CI from `scripts/hb_p1_ci.py`) falls without P1 or REC getting worse, and the TriviaQA drop stays within 2 points.

## 4. Sources (opened unless marked)
- HindsightBench: https://arxiv.org/abs/2607.18867 and /html/2607.18867v2 (related work, references, arm definitions)
- FinCAD: https://arxiv.org/abs/2605.24564, https://arxiv.org/html/2605.24564, https://github.com/waylonli/FinCAD
- Merchant & Levy 2025: https://arxiv.org/html/2512.06607v1, https://github.com/fin-ai-lab/fast-effective-solution-to-lab
- Merchant & Levy 2026: https://arxiv.org/abs/2606.27199, https://arxiv.org/html/2606.27199v2
- ChronoGPT: https://arxiv.org/pdf/2502.21206 (search result), https://arxiv.org/abs/2510.11677, https://huggingface.co/api/models?author=manelalab, https://huggingface.co/api/models/manelalab/chrono-gpt-instruct-v1-20141231, https://github.com/LinyingLyu/ChronoGPT
- DatedGPT: https://arxiv.org/html/2603.11838v1, https://huggingface.co/api/models?search=datedgpt, https://huggingface.co/api/models/datedgpt/datedgpt-2014-instruct, https://huggingface.co/api/models/datedgpt/datedgpt-2024-base
- Time Machine GPT: https://arxiv.org/pdf/2404.18543 (search result only), https://huggingface.co/api/models?search=TiMaGPT
- Simulated ignorance: https://arxiv.org/abs/2601.13717. Prompted cutoffs: https://arxiv.org/abs/2510.02340. Recall prompting: https://arxiv.org/abs/2606.05804
- Memorisation: https://arxiv.org/abs/2504.14765. Anonymisation: https://arxiv.org/abs/2309.17322. LAP test: https://arxiv.org/abs/2512.23847
- Unlearning: https://arxiv.org/abs/2404.05868, https://arxiv.org/abs/2403.03218, https://arxiv.org/abs/2406.08607, https://arxiv.org/abs/2406.10890 (RWKU), https://arxiv.org/abs/2409.18025, https://arxiv.org/abs/2410.08827, https://github.com/locuslab/open-unlearning
- Editing and decoding: https://arxiv.org/abs/2307.12976, https://arxiv.org/abs/2305.14739, https://arxiv.org/abs/2210.15097, https://arxiv.org/abs/2401.08565, https://arxiv.org/abs/2403.05518, https://arxiv.org/abs/2402.16797
- SAEs: https://huggingface.co/api/models?search=gemma-scope-2, https://huggingface.co/api/models/google/gemma-scope-2-12b-it. Qwen Scope for Qwen3.5-27B: unverified (not found by HF search)
- Unverified and not opened: EasyEdit, the Hindcast (2607.14051) abs page, Qwen3.6-27B-AWQ size, and whether DatedGPT's tokenizer is identical to Llama-2's.
