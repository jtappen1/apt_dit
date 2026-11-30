# Pre-registration: Stages 1–2, mixed-patch PixArt-α at 1024 px

Written 2026-11-29 ~10:20 EST, after the Stage 0 gate passed and while the Stage 1 model trains, **before any
Stage 2 sample, metric, or calibration result exists**. Every outcome is reported. Any change to arms, budgets, seeds,
metrics, or rules after this point is listed under "Deviations" with its reason.

## Model (Stage 1)
`src/apt_dit/mixed_pixart.py`: the DiT-S/256 design ported to PixArt-α XL/2 1024-MS. The 128×128 latent is split into 16×16
blocks of 8×8 cells, each tokenized at p ∈ {2,4,8} (16/4/1 tokens; 4,096 when all-fine). Rank-32 LoRA on self-attn q/k/v/out,
cross-attn q/out and MLP fc1/fc2, applied to coarse tokens only (25.3M trainable parameters). Coarse-region noise skip and
fine-grid decoder. Checks: fine positions equal PixArt's (max err 0); in fp32 the token path with an all-fine layout equals
the teacher exactly.
Training (`mixed_pixart_train.py`): self-distillation from teacher samples for COCO train2017 captions (10,000 prompts, about 1,000
with full trajectories), half trajectory states and half re-noised finals, 10% null text, the same layout mix as DiT-S, batch 16,
AdamW 2e-4 cosine, 360 minutes on one B200 (shared with data generation for the first hour). Checkpoint `artifacts/training/pixart_lora32/last.pt`.

## Evaluation protocol (Stage 2)
- Sampler: the pipeline's DPM-Solver++(2M), CFG 4.5, empty-prompt negative, bf16. Teacher = 20 steps (pipeline default).
  The teacher reference is regenerated inside the evaluation run (bf16 sampling is deterministic within a process but not
  across batch compositions: up to LPIPS ~0.1 between runs).
- Prompts: the first 1,000 captions of the held-out COCO val2017 split (`pixart_data.py --split eval`), seeds 3,000,000+i.
  Calibration uses captions 4,744–4,999 of that split (disjoint).
- Arms: teacher at 20/14/10/7/5 steps; `fine_token` (all-fine layout through the token path: the numerical floor of any
  adapted arm); uniform-4 and uniform-8; temporal, joint, joint_random, spatial, spatial_random at target mean tokens
  per step (including the 3 fine warm-up steps) of **3200, 2400, 1600** (78/59/39% of 4,096, as 200/150/100 of 256). τ is
  calibrated separately for temporal and joint (32 calibration images, log-spaced grid, interpolated).
- Metrics: paired LPIPS (AlexNet, images resized to 512 px) against the 20-step teacher image, with 95% paired-bootstrap CIs;
  FID-1K against the 20-step teacher's images on the same prompts (pytorch-fid Inception); CLIP score (openai ViT-L/14, ×100);
  executed GFLOPs per image (`torch.utils.flop_counter`, both CFG branches, all embeddings, heads, decoder and LoRA);
  measured batch-1 bf16 sampling latency (20-step loop incl. selector, excl. text encoding and VAE).

## Decision rules
1. **H1 at 1024 px.** At budget T, joint beats temporal iff (i) the paired LPIPS(joint − temporal) CI upper bound is < 0,
   (ii) FID-T(joint) < FID-T(temporal), and (iii) joint mean tokens ≤ temporal + 32 (0.8%, as +2 of 256).
   H1 is supported iff joint beats temporal at ≥ 2 of the 3 budgets.
2. **Placement.** Same rule for joint vs joint_random and spatial vs spatial_random. Reported per budget.
3. **Fewer-steps baseline.** An adapted arm is *dominated* if some teacher-k arm has both lower-or-equal measured batch-1
   latency and lower-or-equal LPIPS. We report which adapted arms are not dominated, and the same check with GFLOPs.
4. All adapted LPIPS values are read against the `fine_token` floor.

## Known limitations fixed in advance
Smaller evaluation (1,000 prompts, FID-1K) and much less distillation (~6k steps × 16) than DiT-S/256 (5,000 seeds; 12.6k × 256),
because of the time available. A null result here therefore bounds this adapter, not the method in general.

## Deviations
1. 2026-11-29 ~10:25, before any Stage 2 result (only smoke tests with an untrained adapter on training prompts).
   bf16 PixArt sampling turned out to be numerically chaotic: the unmodified pipeline re-run at a different batch size moves
   images by LPIPS ~0.02–0.12, and an all-fine layout routed through the adapter's token path (mathematically identical to the
   teacher) is not bit-identical because of bf16 GEMM/SDPA rounding with different tensor layouts. Added arm `teacher20_b8`
   (teacher re-run at batch 8 instead of 16) as a second floor next to `fine_token`. Decision rules unchanged; LPIPS
   differences are read against both floors.
2. 2026-11-29 ~11:40, before any Stage 2 result. The home-directory disk quota filled up and killed both data generation
   (after 16 of 20 training shards) and training (at step 1,650; last checkpoint step 1,500). Large caches and the PixArt
   data were moved to project storage (symlinked, nothing deleted). Training resumed from the step-1,500 adapter with a
   fresh AdamW state, a new 200-step warm-up and a new 270-minute cosine schedule (total wall-clock training ~6.5 h).
   Steps 1,501–1,650 of the first run are lost. Data generation resumed from shard 16.
