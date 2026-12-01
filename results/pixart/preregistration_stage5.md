# Pre-registration: Stage 5, learned selector and replication of Stage 4 (PixArt-α 1024)

Written 2026-12-01 ~17:50 EST, after Stage 4 (step-gated joint beat temporal at 3/3 budgets) and before the learned
selector was validated or any Stage 5 sample existed. Stages 2-4 stand as reported.

## Learned selector (`src/apt_dit/mixed_pixart_selector.py`)
A small CNN (about 0.2M parameters) predicts the oracle score of `diag_onestep.md`: the adapter's one-step per-block error if the
image were tokenized at p=4 or p=8.
- Inputs: Δ³, the current latent, the Δ³ window scores and the timestep. These are cheap features; there is no extra transformer pass.
- Training targets: teacher-forced errors on the training-set trajectories (first 1,008 COCO train prompts, steps 3-19).
  The last 64 trajectory prompts are held out. Loss: MSE on log error, 6,000 steps.
- τ calibration: grid on calibration captions 4,744-4,775, token counts only.
- Held-out ranking quality (Spearman vs oracle, learned vs Δ³) is reported in `selector_validation.json`. It is **not** a
  gate: Stage 5 runs whatever it shows.

## Arms (fresh eval-split captions 3,000-3,999, never used; seeds 3,000,000+i)
Same frozen adapter (`last.pt`, step 9,902), sampler, CFG, batch size 16 and metrics as Stages 2-4. The reference is the
20-step teacher, regenerated in this run.
- `temporal_T{B}`: temporal (Δ³), Stage 2 τ. Its realized mean tokens is the target at budget B ∈ {3200, 2400, 1600}.
- `gatedM_T{B}`: the Stage 4 arm exactly (temporal rule at steps 3-9, joint rule from step 10, one τ, Δ³ scores).
- `temporal_learnedM_T{B}`: temporal rule with the learned score (image mean of predicted error).
- `gated_learnedM_T{B}`: gated rule (gate = 10) with the learned score.
- All `M` arms: τ searched on token counts only to within ±16 of the target (bracketed secant in log τ, ≤ 8 runs).
  The accepted run is the one evaluated.

## Decision rule (identical to Stages 2-4, per budget)
a beats b iff (i) the paired LPIPS(a − b) 95% bootstrap CI upper bound is < 0, (ii) FID-T(a) < FID-T(b), and (iii) tokens(a) ≤ tokens(b) + 32.
1. **H1‴ (primary).** gated_learned beats temporal_learned at ≥ 2 of 3 budgets. Both use the same score, so this isolates
   spatial adaptivity.
2. **Secondary.** gated_learned vs temporal (Δ³), the baseline of every previous stage.
3. **Replication of Stage 4.** gated vs temporal (Δ³) at ≥ 2 of 3 budgets on these new prompts.
All three are reported whatever the outcome.

## Deviations
(none yet)
