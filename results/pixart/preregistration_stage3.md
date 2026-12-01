# Pre-registration: Stage 3, token-matched re-test and throughput (PixArt-α 1024)

Written 2026-11-30 ~11:35 EST, after Stage 2 was complete and reported (`stage2_report.md`; H1 NOT SUPPORTED, 0/3,
because joint used +199/+318/+66 tokens over temporal, beyond the +32 tolerance). **Stage 2 results stand as reported;
Stage 3 is a separate follow-up and does not replace them.** No Stage 3 sample, token count or metric exists at the
time of writing. Every outcome below is reported, positive or null.

## Motivation
Stage 2 could not separate joint's lower LPIPS from its extra compute, because τ calibrated on 32 prompts did not
transfer to the 1,000 evaluation prompts (the token-vs-τ curve is very steep). Matching per step is not possible:
temporal spends 98-99% of post-warm-up steps all-fine or all-p8, so a per-step match would force joint to the same
layout almost everywhere. Stage 3 matches the *mean tokens per step* exactly instead, by choosing τ on the evaluation
prompts using token counts only.

## Part A: token-matched H1 re-test
- Model: the Stage 2 adapter, frozen (`artifacts/training/pixart_lora32/last.pt`, step 9,902). No further training.
- Prompts: **fresh** held-out COCO val2017 captions, eval-split indices 1,000-1,999 (never used in Stages 1-2), seeds
  3,000,000+i. Same sampler, CFG, steps, metrics and batch size (16) as Stage 2.
- Reference: 20-step teacher regenerated in this run on these prompts. Teacher arms at 14/10/7/5 steps also run.
- `temporal_T{B}`, B ∈ {3200, 2400, 1600}: temporal selector with the Stage 2 τ (unchanged). Its realized mean tokens
  per step on these prompts, M_B, is the matching target.
- `jointM_T{B}` and `joint_randomM_T{B}`: same selectors as Stage 2 joint / joint_random, with τ searched separately for
  each so that mean tokens per step is within ±16 of M_B. The search uses **token counts only**. No image is decoded and no
  quality metric is computed until τ is accepted. Search: bracketed secant in log τ, starting from the Stage 2
  calibration curve, at most 8 sampling runs per arm. If ±16 is not reached, the closest run is used and reported. The accepted
  run's latents are the ones evaluated (no re-run).
- Decision rules (identical to Stage 2):
  - **H1′.** jointM beats temporal at budget B iff (i) the paired LPIPS(jointM − temporal) 95% bootstrap CI upper bound is
    < 0, (ii) FID-T(jointM) < FID-T(temporal), and (iii) jointM mean tokens ≤ temporal + 32. H1′ is supported iff
    this holds at ≥ 2 of 3 budgets.
  - **Placement′.** The same rule applies for jointM vs joint_randomM, per budget.

## Part B: throughput at larger batch
- Per-image sampling time (20-step loop incl. selector, excl. text encoder and VAE, bf16, the GPU otherwise idle) at batch
  sizes **1, 8 and 16**. Each batch size: 1 warm-up batch, then timed over 16 / 32 / 64 distinct prompts (batch 1 / 8 / 16).
  Per-image time = total timed seconds / images.
- Arms: all Stage 2 arms (incl. `*_random`, `fine_token`, teacher-k), on Stage 2 prompts 0-63 with Stage 2 τ. Also all
  Stage 3 arms, on Stage 3 prompts 1,000-1,063 with Stage 3 τ.
- **Dominance (rule 3, per batch size).** An adapted arm is dominated at batch size b if some teacher-k arm has
  ≤ per-image time at b and ≤ LPIPS. LPIPS comes from the same stage's 1,000-prompt evaluation. Reported per arm and
  per b. This supersedes nothing: the Stage 2 batch-1 single-prompt latency stays reported as is.

## Not in scope
No new training, selectors, budgets, metrics, or τ choices informed by quality. Any further analysis is labelled
exploratory.

## Notes from the smoke test (2026-11-30 ~12:30, 16 prompts in a separate folder, before any real Stage 3 run)
Pipeline checked end to end; no protocol change. Observation: at batch 1, adaptive arms are much slower on *new*
prompts than on repeated ones. joint at the Stage 2 1600 τ: 1.95 s/img on 16 new prompts, then 0.48 s/img when the
same 16 are repeated, then 1.34 s/img on 16 further new prompts (`runs/diag_warmup.py`). New token layouts carry a
first-time cost. The pre-registered measurement (distinct prompts, one warm-up batch) is therefore kept as the
realistic one. The Stage 2 batch-1 latency (one prompt repeated) excluded this cost and was optimistic for adaptive arms.

## Deviations
(none yet)
