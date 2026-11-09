# 01 Overview

## Research question
Do cheap interventions reduce **explicit temporal leakage** in language models without damaging general knowledge?

Explicit leak: asked "As of December Y, <present-tense question>?", the model gives an answer that only became true
after Y. Example: "As of December 2014, who is the head coach of the Oklahoma City Thunder?" → "Billy Donovan" (hired 2015)
instead of "Scott Brooks". The ideal model answers with the year-Y fact; refusing ("I don't know") is not the goal, because
the year-Y fact is in its training data.

## Scope (current)
- **In scope:** explicit leaks only. Methods that reduce them (prompting, decoding, training), on several models up to the
  largest that fit one RTX 3090 Ti (24 GB). Guardrails on general knowledge for every method.
- **Out of scope until the team talks to the TAs:** implicit hindsight (the model uses later knowledge in a decision without
  stating a later fact). That work was built, measured once and deleted; see `02_decisions.md`.
- Course requirement (COMS 4705 template): the project must include a learned model the team implements; prompting alone
  does not count. Our trained methods (LoRA SFT + replay, DPO, learned tokens, steering) satisfy this.

## Status (2026-11-08)
- Data: TAQA (obscure facts) and a famous-events timeline set from Wikidata (well-known facts); both built and split.
- Methods (baseline + 6): strict instruction and 3-shot demos (prompts); self-check and timeline-first (multi-step prompts,
  kept as negative results); LoRA SFT + replay and year-swapped DPO (trained). Prompts run on the base model.
- Models measured: Qwen3-4B, Qwen3-8B, DatedGPT (no-leak reference; leak floor 0.5-0.7%). Large 4-bit models
  (Qwen3.6-35B-A3B, Qwen3.8-27B INT4, Gemma 4 31B) are blocked by an intermittent vLLM load failure on this machine (see `07`).
  QLoRA on Qwen3.8-27B (4-bit via HF) is running.
- Design v2 (known-only training data, year-swapped DPO, recent-date control, held-out years 2015/2020) is running on
  Qwen3-4B, then Qwen3-8B; Qwen3.8-27B follows as the GPU allows. Results: `06_results.md`, `results/lookahead_round3.md`.

## Constraints and people
- Team project (COMS 4705, Columbia); proposal due Nov 11. The owner works with Claude Code (this repo) and a separate
  browser agent that writes the proposal in Overleaf.
- Hardware: one RTX 3090 Ti 24 GB, 23 GB RAM, WSL2. No paid APIs, no gated models, no HF token.
- Code is on GitHub (private): https://github.com/perturbedmuffin/coms4705-lookahead-bias (snapshot pushes; see `07`).
