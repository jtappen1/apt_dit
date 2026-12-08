# Stage 4: step-gated joint vs temporal, token-matched (PixArt-α 1024)

Pre-registration: `preregistration_stage4.md`. Fresh prompts (eval split 2,000-2,999); same frozen adapter, sampler and metrics as Stages 2-3. gated = temporal rule at steps 3-9, joint rule from step 10; one τ chosen on token counts only to match temporal (±16).

| Arm | τ | Tokens/step | target | search runs | GFLOPs/img | FID-T | LPIPS [95% CI] | CLIP |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| teacher20 | — | 4096.0 | — | — | 260381 | 0.00 | 0.0000  | 26.04 |
| temporal_T3200 | 0.0567 | 2967.2 | — | — | 187406 | 56.35 | 0.2025 [0.1948, 0.2107] | 25.50 |
| gatedM_T3200 | 0.0533 | 2953.7 | 2967.2 | 1 | 180128 | 30.18 | 0.1891 [0.1849, 0.1935] | 25.87 |
| temporal_T2400 | 0.0629 | 2059.3 | — | — | 128933 | 98.78 | 0.3358 [0.3282, 0.3423] | 25.24 |
| gatedM_T2400 | 0.0637 | 2069.9 | 2059.3 | 3 | 126289 | 67.33 | 0.3291 [0.3232, 0.3347] | 25.49 |
| temporal_T1600 | 0.0698 | 1501.0 | — | — | 93061 | 124.14 | 0.4119 [0.4069, 0.4170] | 25.12 |
| gatedM_T1600 | 0.0704 | 1511.0 | 1501.0 | 3 | 92742 | 105.16 | 0.4096 [0.4048, 0.4143] | 25.22 |

## Pre-registered decisions

| Contrast | Tokens (a / b) | FID-T (a / b) | ΔLPIPS [95% CI] | (i) | (ii) | (iii) | beats |
|---|---|---|---|:-:|:-:|:-:|:-:|
| gatedM_vs_temporal_T3200 | 2953.7 / 2967.2 | 30.18 / 56.35 | -0.0133 [-0.0191, -0.0077] | ✓ | ✓ | ✓ | ✓ |
| gatedM_vs_temporal_T2400 | 2069.9 / 2059.3 | 67.33 / 98.78 | -0.0067 [-0.0104, -0.0028] | ✓ | ✓ | ✓ | ✓ |
| gatedM_vs_temporal_T1600 | 1511.0 / 1501.0 | 105.16 / 124.14 | -0.0023 [-0.0039, -0.0008] | ✓ | ✓ | ✓ | ✓ |

**H1″ (step-gated, token-matched)**: gated beats temporal at 3/3 budgets → **SUPPORTED**
