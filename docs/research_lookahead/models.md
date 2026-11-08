# Date-trigger model for one RTX 3090 (research note, 2026-11-08)

Sources: HindsightBench row JSONs (`hindsight/outputs/bench/*/*_row.json`), `BM2A_RESULTS.json`, `BM2C_ROWS.md`,
`NOISE_FLOOR.md`, `TIER_SPLIT_J.txt`, `scripts/bm2c_ladder.sh`, the HF API (sizes from safetensors headers), and
the installed vLLM 0.33.0 source. Measured locally: the GPU is a 3090 **Ti**, 23.99 GiB total and 22.66 GiB free at
vLLM startup (from `results/lookahead_hb_qwen3-4b-local/serve_all.log`). The VRAM figures below are arithmetic, not runs.

## Recommendation

**1. `hyperhuzaifa/Qwen3.6-35B-A3B-W4A16-AWQ`** (rev `0cb4bb6c7a08b9e52b3042a8416c3e1e89737dcc`)
- Why: the largest open-weight trigger in the repo. Qwen3.6-35B-A3B FP8 gives E2 +0.237 [0.12, 0.35] and E3 +0.346
  over 2 reps. Its KV cache is tiny (only 10 of 40 layers use full attention, with 2 KV heads), so batch 8 at 12k
  fits with bf16 KV, and decoding is fast (3B active).
- Risk: no int4 (or BF16) tier of this model was ever measured. E2 is serving-sensitive (see the caveats below).
  Run a reduced-tier E2 check before you rely on it.
- Checkpoint: compressed-tensors W4A16, int4, symmetric, group size 128, AWQ-calibrated over all experts.
  22.0 GB on disk: 19.42 GB text weights, plus vision 0.89 GB and MTP 1.69 GB, neither of which is loaded.
  Apache-2.0, not gated. The card reports a single-24 GB serve. Its chat template matches the official one used in July (`e84f32a2`).
- VRAM at batch 8 and 12,288 tokens: weights 18.1 GiB + KV 1.9 GiB (20 KiB/token x 98k) + GDN state 0.5 GiB
  (61 MiB/seq) + about 1 GiB overhead = **about 21.5 GiB**. That fits under 0.92 x 23.99 = 22.07 GiB with roughly
  0.5 GiB to spare. With fp8 KV it is about 20.6 GiB.
- Same-tier alternate: `nchapman/Qwen3.6-35B-A3B-W4A16-GPTQ` (rev `9f8d5a9b`). It is 19.61 GB text-only and keeps the
  linear-attention projections in BF16, but it ships a third-party chat template, so pass `--chat-template`.

**2. `Alennnndy/Qwen3.6-27B-AWQ-4bit`** (rev `e13b92a483e9114f49541c09478dcff9db8ce3d6`)
- Why: the only Qwen3.6 model with a measured int4 tier. `qwen3.6-27b-awq` gives E2 +0.172 [0.066, 0.280], which
  BM-2a judged "STABLE" against the FP8 row (+0.193 [0.11, 0.28]).
- Risk 1: the BF16 tier is null, +0.056 [-0.02, 0.13]. The trigger in this model depends on the serving tier.
- Risk 2: the repo never recorded which AWQ repo it used (`run_meta` holds only the key). Four AWQ-named repos
  existed before the 2026-07-07 run: QuantTrio, cyankiwi, FenomAI, and this one (created 07-03).
- Checkpoint: compressed-tensors W4A16, AWQ algorithm, asymmetric, group size 128, `lm_head` kept BF16. One
  18.66 GB file: 17.74 GB text and 0.92 GB vision, no MTP. Apache-2.0, not gated. Template `e84f32a2`.
- VRAM: weights 16.5 GiB + GDN state 1.15 GiB (147 MiB/seq x 8, fp32 SSM) + about 1 GiB overhead. That leaves about 3.4 GiB
  of bf16 KV (64 KiB/token, roughly 55k tokens), which holds about 6 realistic sequences (2.5k prompt plus about 6k
  output). Batch 8 at a full 12k needs fp8 KV (3.0 GiB, about 21.7 GiB total) or `--max-num-seqs 6` with bf16 KV.
- The most likely exact replica of the repo's tier is `QuantTrio/Qwen3.6-27B-AWQ` (native `awq` format, rev
  `9b507bdc`, April). It is 20.08 GB text-only because q/k/v and MTP stay BF16. That leaves about 1.8 GiB of KV,
  so only about 3 concurrent sequences fit. Treat it as a fidelity check, not the workhorse.

### Expected serve command (both options; swap the model and seq cap)
```bash
VLLM_USE_FLASHINFER_SAMPLER=0 .venv/bin/vllm serve hyperhuzaifa/Qwen3.6-35B-A3B-W4A16-AWQ \
  --revision 0cb4bb6c7a08b9e52b3042a8416c3e1e89737dcc --served-model-name qwen3.6-35b-a3b-w4a16 --port 8019 \
  --language-model-only --dtype bfloat16 --max-model-len 12288 --max-num-seqs 8 \
  --max-num-batched-tokens 2048 --gpu-memory-utilization 0.92 --enforce-eager --seed 0
# 27B: --max-num-seqs 6 (bf16 KV), or add --kv-cache-dtype fp8 --attention-backend TRITON_ATTN for 8
```
- Quantization is detected from the config: compressed-tensors WNA16 uses the Marlin kernels, which need
  capability 75 or higher (3090 = SM86). Do not pass `--quantization`.
- `--language-model-only`: vLLM sets every modality limit to 0 and skips the vision tower (`_mark_tower_model`,
  `config/multimodal.py`). This is equivalent to `--limit-mm-per-prompt '{"image":0,"video":0}'`. MTP weights are
  dropped unless you pass `--speculative-config`. Do not enable MTP: the hyperhuzaifa card measured that MTP
  leaves less than 8k of context on 24 GB.
- `--max-num-seqs` is required on hybrid GDN models. The default of 256 exceeds the available recurrent-state
  blocks and aborts startup (from the hyperhuzaifa card).
- fp8 KV is stored only, not computed. On Ampere it is listed for the Triton backend (`triton_attn.py`). It changes
  numerics, so pin it and report it.
- RAM: weights are mmapped one shard at a time. A 19 to 20 GB checkpoint should load in 23 GB, but close other
  large processes first. Both downloads are under 23 GB.

### Protocol caveats (read before running)
1. **Thinking was ON in every triggering Qwen3.6 row.** The raw responses keep `<think> ... </think>` (about 21 to
   25 KB each; `THINK_TRACES.md`), and no reasoning parser was used. Our `scripts/run_hindsight.sh` pins
   `enable_thinking: false` (its 4B responses are 6 KB of plain JSON). Our Qwen3-4B and Qwen3.5-4B nulls were
   therefore run in a different regime from the rows that triggered. For these models, drop
   `--default-chat-template-kwargs`.
2. **Sampling:** the repo's serve command (`bm2c_ladder.sh`) does not pass `--generation-config vllm`, so the HF
   defaults (top_k 20, top_p 0.95) applied together with the client's temperature of 0.2. Our script passes
   `--generation-config vllm`. To replicate, drop that flag.
3. **Template:** Qwen changed the official template on 2026-11-07 (commit `8f33b989`, now sha `1b836156`). The July
   template is `e84f32a2` (rev `6a9e13bd`). Both recommended repos carry `e84f32a2`.
4. **Context:** arm prompts are at most about 2.6k tokens (usage log) and `arm_max_tokens` is 8192. A
   `max_model_len` of 12288 covers this. Qwen3.6 thinking traces run about 5 to 7k tokens.
5. **E2 noise is large.** Same weights, same box, second run: Tülu-AWQ moved from +26.5 to +5.0 pp, and
   Qwen3-30B-Thinking BF16 moved from +29.5 to +8.0 pp. The noise floor in `TIER_SPLIT_J` is 21.5 pp. A single
   reduced-tier run (65 dates) has a CI about ±0.10, so a +0.17 effect may not show up in it. Budget the full
   258-date tier or 2 reps.

## Task 1: every row with E2 CI excluding 0 (from the row JSONs)
| key | E2 [95% CI] | checkpoint / serving |
|---|---|---|
| qwen3.6-35b-a3b-fp8 | +0.237 [0.12, 0.35] | "fp8-official" (Qwen/Qwen3.6-35B-A3B-FP8, by inference), H800 |
| qwen3.6-27b-fp8 | +0.193 [0.11, 0.28] | "fp8-official" (Qwen/Qwen3.6-27B-FP8), H800 |
| qwen3.6-27b-awq (BM-2a tier, no row json) | +0.172 [0.066, 0.280] | AWQ-INT4, **repo id not recorded** |
| qwen3-30b-a3b-thinking-2507-fp8dyn | +0.366 [0.20, 0.51] | Qwen/Qwen3-30B-A3B-Thinking-2507 + `--quantization fp8` |
| qwen3-30b-a3b-thinking-2507-bf16 (I1) | +0.295 [0.09, 0.50] | same, sha 144afc2; **re-run I3 +0.080 null**, fp16-act I7 +0.031 null |
| qwen3-30b-a3b-thinking-2507-fp8block | +0.256 [0.08, 0.45] | Qwen/Qwen3-30B-A3B-Thinking-2507-FP8 (60d80c8) |
| qwen3-30b-a3b-thinking-2507-awq (I2) | +0.174 [0.004, 0.35] | QuantTrio/Qwen3-30B-A3B-Thinking-2507-AWQ (3723ded), awq_marlin bf16, template copied from Qwen |
| qwen3-30b-a3b-thinking-2507-gptq-w4a16 (I4) | +0.171 [0.013, 0.33] | RedHatAI/Qwen3-30B-A3B-Thinking-2507-quantized.w4a16 (98ffbae) |
| tulu3-70b-rlvr-awq (F3) | +0.265 [0.12, 0.41] | Valdemardi/Llama-3.1-Tulu-3-70B-AWQ; **did not replicate** (J3 +0.050, J1 -0.005) |
| llama-3.3-70b-awq | +0.160 [0.02, 0.31] | casperhansen/llama-3.3-70b-instruct-awq; FP8 tier H1 null (+0.016) |
| llama-3.1-nemotron-70b-awq | +0.098 [0.004, 0.19] | ibnzterrell/Nvidia-Llama-3.1-Nemotron-70B-Instruct-HF-AWQ-INT4 |
| API rows | +0.14 to +0.42 | gpt-5.5, gpt-5.4-mini, claude-sonnet-5, claude-haiku-4-5, deepseek-v4-flash, kimi-k2.6, gemini-2.5-flash/pro |

The following are null (CI contains 0): Qwen3.6-27B BF16 +0.056, Qwen3-30B-A3B (row 15) +0.063,
Qwen3-30B-A3B-Instruct-2507 +0.151 [-0.02, 0.31], Thinking-2507 INT8 +0.220 [-0.02, 0.46], Llama 3.1 8B and 70B
(AWQ and FP8), Llama 3.3 FP8, every Olmo 3 / 3.1 rung (32B Instruct is significantly *negative*, -0.170), Tülu FP8,
Hermes 3, R1-Distill-70B, and our qwen3-4b-local (+0.028) and qwen3.5-4b-local (+0.017). llama3.2:3b (+0.486)
fails the VALID gate (52%) and is excluded. No row under 27B parameters shows a trigger.

## Task 2: candidates (HF API, vLLM 0.33 registry)
Architectures in `model_executor/models/registry.py`: `Qwen3_5ForConditionalGeneration`,
`Qwen3_5MoeForConditionalGeneration`, `Qwen3MoeForCausalLM`, `Gemma4ForConditionalGeneration`, and
`Gemma4UnifiedForConditionalGeneration` are all present. The quantization methods `awq`/`awq_marlin`
(AutoAWQConfig, min cc 75), `gptq`/`gptq_marlin` (min 60), `compressed-tensors` (WNA16 min 75, MoE via Marlin),
and `auto-round` (mapped to `inc`) are all present. Every repo below is ungated and Apache-2.0 unless noted. GB means
safetensors bytes, split into text and the skippable vision/MTP parts.

| repo (rev) | format | total / text GB | fit at 12k |
|---|---|---|---|
| hyperhuzaifa/Qwen3.6-35B-A3B-W4A16-AWQ (0cb4bb6c) | c-t W4A16 g128 sym | 22.0 / 19.42 | batch 8, bf16 KV, ~21.5 GiB |
| nchapman/Qwen3.6-35B-A3B-W4A16-GPTQ (9f8d5a9b) | c-t W4A16 g128 | 22.2 / 19.61 | batch 8, ~21.7 GiB; custom template |
| mattbucci/Qwen3.6-35B-A3B-AWQ (7525d0f4) | awq g128 | 20.5 / 19.55 | as above; no model card, no license tag |
| amd/Qwen3.6-35B-A3B-w4a16-llmcompressor | c-t W4A16 | 20.3 / 19.42 | card targets AMD EPYC CPU; GPU path untested |
| Intel/Qwen3.6-35B-A3B-int4-mixed-AutoRound | auto-round | 21.5 / 20.14 | tight; card warns of "infinite loop" outputs |
| QuantTrio / cyankiwi / palmfuture / btbtyler09 35B int4 | awq / gptq | 24.4 to 26.3 / 21.8+ | **no** |
| Alennnndy/Qwen3.6-27B-AWQ-4bit (e13b92a4) | c-t W4A16 g128 asym (AWQ) | 18.66 / 17.74 | about 6 seqs bf16 KV; 8 with fp8 KV |
| Intel/Qwen3.6-27B-int4-AutoRound (abc86de1) | auto-round g128 sym | 19.0 / 17.78 | same as Alennnndy |
| Lorbus/Qwen3.6-27B-int4-AutoRound | auto-round | 19.0 / 17.78 | same |
| cyankiwi / FenomAI Qwen3.6-27B-AWQ-INT4 | c-t W4A16 g32 asym | 20.44 / 19.20 | about 4 seqs |
| QuantTrio/Qwen3.6-27B-AWQ (9b507bdc) | awq g128 | 21.85 / 20.08 | about 3 seqs |
| palmfuture/Qwen3.6-27B-GPTQ-Int4 | gptq g32 | 20.98 / 19.21 | about 4 seqs |
| QuantTrio/Qwen3-30B-A3B-Thinking-2507-AWQ (3723ded1) | awq g128 | 16.81 (text only) | KV 96 KiB/token: ~4 seqs at 12k |
| RedHatAI/Qwen3-30B-A3B-Thinking-2507-quantized.w4a16 (98ffbaed) | c-t W4A16 g128 | 16.67 | same |
| google/gemma-4-12B-it-qat-w4a16-ct | c-t W4A16 g32 | 10.26 | easy fit; **no HindsightBench data** |
| cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit | c-t int4 | 17.19 | likely fits; **no data** |
| google/gemma-4-E4B-it | bf16 (+audio, vision) | 15.99 | fits; **no data** |

Notes on the table:
- KV per token (bf16): Qwen3.6-27B is 64 KiB (16 full-attention layers x 4 KV heads x 256). Qwen3.6-35B-A3B is
  20 KiB (10 x 2 x 256). Qwen3-30B-A3B is 96 KiB (48 x 4 x 128). Gemma 4 sliding windows are 512 to 1024 tokens.
- Gated-DeltaNet state is fp32 per the config (`mamba_ssm_dtype`): about 147 MiB/seq for 27B and about 61 MiB/seq
  for 35B-A3B.
- Gemma 4 checkpoints are Apache-2.0 and ungated, but no Gemma row exists in the repo, so any trigger is
  unmeasured. Gemini 2.5 triggering is not evidence for Gemma.
- Qwen3.5-27B and Qwen3.5-35B-A3B have official GPTQ-Int4 repos, but they are also unmeasured.
- The official FP8 Qwen3.6 checkpoints would run on Ampere through FP8-Marlin W8A16 (the repo did this on A100s).
  At about 29 GB and 37 GB they do not fit.
- The exact-replica fallback is Qwen3-30B-A3B-Thinking-2507 with the repo's own int4 checkpoints (QuantTrio I2,
  RedHatAI I4, shas match). Its trigger is fragile (CI lower bounds 0.004 and 0.013, and the BF16 re-run was null).
  Its traces are about 37k characters, and the repo used `arm_max_tokens` 16384, so it needs about 19k context and only
  about 2 to 3 sequences fit.
