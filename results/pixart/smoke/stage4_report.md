# Stage 4: step-gated joint vs temporal, token-matched (PixArt-α 1024)

Pre-registration: `preregistration_stage4.md`. Fresh prompts (eval split 2,000-2,999); same frozen adapter, sampler and metrics as Stages 2-3. gated = temporal rule at steps 3-9, joint rule from step 10; one τ chosen on token counts only to match temporal (±16).

| Arm | τ | Tokens/step | target | search runs | GFLOPs/img | FID-T | LPIPS [95% CI] | CLIP |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| teacher20 | — | 4096.0 | — | — | 260381 | 0.00 | 0.0000  | 27.34 |
| temporal_T3200 | 0.0567 | 2910.4 | — | — | 183751 | 151.41 | 0.2151 [0.1517, 0.2859] | 26.04 |
| gatedM_T3200 | 0.0543 | 2890.4 | 2910.4 | 2 | 176121 | 70.97 | 0.2041 [0.1704, 0.2421] | 26.84 |
| temporal_T2400 | 0.0629 | 2118.4 | — | — | 132694 | 235.15 | 0.3200 [0.2703, 0.3655] | 25.80 |
| gatedM_T2400 | 0.0643 | 2069.0 | 2118.4 | 2 | 126227 | 167.64 | 0.3289 [0.2954, 0.3640] | 26.34 |
| gatedM_T1600 | 0.0704 | 1493.6 | 1458.4 | 2 | 91459 | 253.17 | 0.3982 [0.3657, 0.4324] | 25.88 |
| temporal_T1600 | 0.0698 | 1458.4 | — | — | 90313 | 302.98 | 0.4042 [0.3718, 0.4379] | 25.73 |

## Pre-registered decisions

| Contrast | Tokens (a / b) | FID-T (a / b) | ΔLPIPS [95% CI] | (i) | (ii) | (iii) | beats |
|---|---|---|---|:-:|:-:|:-:|:-:|
| gatedM_vs_temporal_T3200 | 2890.4 / 2910.4 | 70.97 / 151.41 | -0.0109 [-0.0457, +0.0245] | ✗ | ✓ | ✓ | ✗ |
| gatedM_vs_temporal_T2400 | 2069.0 / 2118.4 | 167.64 / 235.15 | +0.0089 [-0.0202, +0.0426] | ✗ | ✓ | ✓ | ✗ |
| gatedM_vs_temporal_T1600 | 1493.6 / 1458.4 | 253.17 / 302.98 | -0.0060 [-0.0110, -0.0019] | ✓ | ✓ | ✗ | ✗ |

**H1″ (step-gated, token-matched)**: gated beats temporal at 0/3 budgets → **NOT SUPPORTED**
