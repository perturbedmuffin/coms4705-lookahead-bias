# Project Context
_Last updated: 2026-11-08 22:30_

## What We're Working On
Reducing explicit temporal leakage ("As of December Y, ..." answered with a later fact) across models, with guardrails.
Full, organized context is in `Project_context/` (start at `Project_context/README.md`); this file is a short pointer.
Next: run the method grid on Qwen3.8-27B and Gemma 4 31B, fix the Qwen3.6-35B load (use a vLLM server), DatedGPT reference,
QLoRA on Qwen3.8-27B. Keep `Project_context/` current and push snapshots to GitHub after milestones.

## Project Overview
COMS 4705 team project; proposal due Nov 11. See `Project_context/01_overview.md`.

## Key Paths & Files
See `Project_context/README.md` (repo map) and `Project_context/07_infrastructure.md` (how to run).

## Architecture & Decisions
See `Project_context/02_decisions.md`. Owner rule: no backwards compatibility; delete killed work, log one line.

## Session History
See `Project_context/09_history.md`.
