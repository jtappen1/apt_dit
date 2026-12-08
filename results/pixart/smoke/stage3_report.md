# Stage 3: token-matched H1 re-test and throughput (PixArt-α 1024)

Pre-registration: `preregistration_stage3.md`. Fresh prompts (eval split 1,000-1,999); same frozen adapter, sampler and metrics as Stage 2. jointM / joint_randomM τ chosen on token counts only to match temporal (±16).

## Part A: matched arms

| Arm | τ | Tokens/step | target | search runs | GFLOPs/img | FID-T | LPIPS [95% CI] | CLIP |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| teacher20 | — | 4096.0 | — | — | 260381 | 0.00 | 0.0000  | 27.00 |
| joint_randomM_T3200 | 0.0531 | 3326.0 | 3155.2 | 2 | 205976 | 139.09 | 0.2241 [0.1985, 0.2535] | 26.30 |
| temporal_T3200 | 0.0567 | 3155.2 | — | — | 199632 | 145.08 | 0.1700 [0.1040, 0.2486] | 26.95 |
| jointM_T3200 | 0.0501 | 3165.1 | 3155.2 | 1 | 194269 | 71.16 | 0.1629 [0.1229, 0.2117] | 27.47 |
| teacher14 | — | 4096.0 | — | — | 182267 | 68.04 | 0.1486 [0.1218, 0.1787] | 26.92 |
| joint_randomM_T2400 | 0.0654 | 2472.0 | 2324.8 | 2 | 149499 | 219.29 | 0.3677 [0.3268, 0.4102] | 25.13 |
| temporal_T2400 | 0.0629 | 2324.8 | — | — | 145967 | 229.16 | 0.3053 [0.2258, 0.3802] | 25.84 |
| teacher10 | — | 4096.0 | — | — | 130190 | 92.16 | 0.2263 [0.1934, 0.2591] | 26.63 |
| jointM_T2400 | 0.0654 | 2175.1 | 2324.8 | 2 | 129293 | 156.92 | 0.3486 [0.3039, 0.3952] | 25.37 |
| joint_randomM_T1600 | 0.0714 | 1745.4 | 1590.4 | 2 | 103016 | 261.79 | 0.4223 [0.3858, 0.4601] | 24.74 |
| temporal_T1600 | 0.0698 | 1590.4 | — | — | 98822 | 290.95 | 0.4110 [0.3586, 0.4566] | 24.47 |
| jointM_T1600 | 0.0714 | 1580.6 | 1590.4 | 1 | 91752 | 209.99 | 0.4258 [0.3910, 0.4621] | 24.85 |
| teacher7 | — | 4096.0 | — | — | 91133 | 117.85 | 0.3819 [0.3469, 0.4152] | 25.98 |
| teacher5 | — | 4096.0 | — | — | 65095 | 184.69 | 0.5119 [0.4673, 0.5549] | 24.83 |

## Pre-registered decisions

| Contrast | Tokens (a / b) | FID-T (a / b) | ΔLPIPS [95% CI] | (i) | (ii) | (iii) | beats |
|---|---|---|---|:-:|:-:|:-:|:-:|
| jointM_vs_temporal_T3200 | 3165.1 / 3155.2 | 71.16 / 145.08 | -0.0070 [-0.0537, +0.0383] | ✗ | ✓ | ✓ | ✗ |
| jointM_vs_joint_randomM_T3200 | 3165.1 / 3326.0 | 71.16 / 139.09 | -0.0611 [-0.0833, -0.0364] | ✓ | ✓ | ✓ | ✓ |
| jointM_vs_temporal_T2400 | 2175.1 / 2324.8 | 156.92 / 229.16 | +0.0433 [-0.0086, +0.1091] | ✗ | ✓ | ✓ | ✗ |
| jointM_vs_joint_randomM_T2400 | 2175.1 / 2472.0 | 156.92 / 219.29 | -0.0191 [-0.0343, -0.0047] | ✓ | ✓ | ✓ | ✓ |
| jointM_vs_temporal_T1600 | 1580.6 / 1590.4 | 209.99 / 290.95 | +0.0148 [-0.0128, +0.0510] | ✗ | ✓ | ✓ | ✗ |
| jointM_vs_joint_randomM_T1600 | 1580.6 / 1745.4 | 209.99 / 261.79 | +0.0035 [-0.0130, +0.0184] | ✗ | ✓ | ✓ | ✗ |

**H1′ (token-matched)**: jointM beats temporal at 0/3 budgets → **NOT SUPPORTED**

## Part B: per-image sampling time (s) by batch size

### Stage 2 arms

| Arm | LPIPS | b=1 | b=8 | b=16 | dominated at b=1 | b=8 | b=16 |
|---|---:|---:|---:|---:|---|---|---|
| joint_random_T1600 | 0.4105 | 1.747 | 0.619 | 0.554 | **none** | **none** | **none** |
| teacher5 | 0.5131 | 0.160 | 0.109 | 0.106 | — | — | — |

### Stage 3 arms

| Arm | LPIPS | b=1 | b=8 | b=16 | dominated at b=1 | b=8 | b=16 |
|---|---:|---:|---:|---:|---|---|---|
| joint_randomM_T1600 | 0.4223 | 1.449 | 0.594 | 0.532 | **none** | **none** | **none** |
| temporal_T1600 | 0.4110 | 0.475 | 0.311 | 0.384 | **none** | **none** | **none** |
| jointM_T1600 | 0.4258 | 1.903 | 0.536 | 0.454 | **none** | **none** | **none** |
| teacher5 | 0.5119 | 0.162 | 0.109 | 0.106 | — | — | — |

