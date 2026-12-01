# Pre-registration: Stage 4, step-gated joint vs temporal (token-matched H1 re-test)

Written 2026-12-01, before any Stage 4 sample, token count or metric exists. **Stages 2 and 3 stand as reported**
(H1 not supported: 0/3 budgets in Stage 2, 1/3 in Stage 3). Stage 4 is one further, pre-specified attempt.
Its outcome is reported whatever it is, and no further H1 variant will be run on these prompts.

## Motivation (exploratory, from data disjoint from the test prompts)
`diag_onestep.md` is a teacher-forced one-step error diagnostic on eval-split captions 4,776-4,903. It is not
pre-registered. At equal tokens per step, mixed layouts placed by the Δ³ score have higher error than temporal's
uniform options in early steps and lower error in late steps. Averaged over budgets 1600/2400/3200, the switch is
between step 9 (+8%) and step 10 (−6%), and it stays negative through step 19. The joint arm of Stages 2-3 mixed from
step 3 and so paid the early-step cost.

## Arm
`gated`: identical to temporal (image-level decision from the mean Δ³ score) for steps 3-9, and identical to joint
(per-block decision) for steps 10-19, with **one shared τ**. The gate is fixed at **step 10** by the rule "first step
from which the budget-averaged Δ³-mixed vs temporal-frontier excess error is negative at every remaining step",
applied to the diagnostic above. Steps 0-2 are the usual all-fine warm-up.

## Protocol (same as Stage 3)
- Model: the Stage 2 adapter, frozen (`artifacts/training/pixart_lora32/last.pt`, step 9,902).
- Prompts: **fresh** eval-split captions 2,000-2,999 (never used), seeds 3,000,000+i. Same sampler, CFG, batch size 16 and metrics.
- Reference: the 20-step teacher, regenerated in this run on these prompts.
- `temporal_T{B}`, B ∈ {3200, 2400, 1600}: temporal with the Stage 2 τ. Its realized mean tokens per step is the target.
- `gatedM_T{B}`: τ searched on token counts only to be within ±16 of the target. Search: bracketed secant in log τ,
  at most 8 sampling runs. No image is decoded and no quality metric is computed before τ is accepted. The accepted run is the one evaluated.

## Decision rule (identical to Stages 2-3)
At budget B, gated beats temporal iff (i) the paired LPIPS(gated − temporal) 95% bootstrap CI upper bound is < 0,
(ii) FID-T(gated) < FID-T(temporal), and (iii) gated mean tokens ≤ temporal + 32. **H1″ is supported iff this holds at
≥ 2 of 3 budgets.**

## Reporting
All four H1 tests (Stage 2, Stage 3, Stage 4, and the diagnostic that motivated Stage 4) are reported together. The
gate was chosen from diagnostic data, which is disclosed. A positive result here supports "spatial adaptivity helps
when restricted to late steps", not the original ungated joint selector.

## Deviations
(none yet)
