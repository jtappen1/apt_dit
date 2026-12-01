# Stage 3: token-matched H1 re-test and throughput (PixArt-α 1024)

Pre-registration: `preregistration_stage3.md`. Fresh prompts (eval split 1,000-1,999); same frozen adapter, sampler and metrics as Stage 2. jointM / joint_randomM τ chosen on token counts only to match temporal (±16).

## Part A: matched arms

| Arm | τ | Tokens/step | target | search runs | GFLOPs/img | FID-T | LPIPS [95% CI] | CLIP |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| teacher20 | — | 4096.0 | — | — | 260381 | 0.00 | 0.0000  | 26.18 |
| temporal_T3200 | 0.0567 | 2980.3 | — | — | 188285 | 56.11 | 0.1965 [0.1888, 0.2043] | 25.70 |
| joint_randomM_T3200 | 0.0577 | 2988.0 | 2980.3 | 4 | 183088 | 60.97 | 0.2676 [0.2642, 0.2711] | 25.64 |
| teacher14 | — | 4096.0 | — | — | 182267 | 22.86 | 0.1395 [0.1348, 0.1442] | 26.21 |
| jointM_T3200 | 0.0519 | 2982.0 | 2980.3 | 3 | 181737 | 30.11 | 0.1893 [0.1853, 0.1933] | 26.01 |
| temporal_T2400 | 0.0629 | 2096.8 | — | — | 131352 | 96.23 | 0.3289 [0.3217, 0.3365] | 25.48 |
| teacher10 | — | 4096.0 | — | — | 130190 | 30.70 | 0.2296 [0.2243, 0.2349] | 26.19 |
| joint_randomM_T2400 | 0.0676 | 2106.7 | 2096.8 | 3 | 126357 | 90.47 | 0.3716 [0.3673, 0.3759] | 25.40 |
| jointM_T2400 | 0.0648 | 2096.7 | 2096.8 | 3 | 125123 | 57.29 | 0.3380 [0.3333, 0.3430] | 25.79 |
| temporal_T1600 | 0.0698 | 1504.8 | — | — | 93292 | 123.86 | 0.4105 [0.4057, 0.4154] | 25.17 |
| teacher7 | — | 4096.0 | — | — | 91133 | 39.64 | 0.3513 [0.3455, 0.3573] | 26.07 |
| joint_randomM_T1600 | 0.0730 | 1503.2 | 1504.8 | 3 | 88389 | 108.62 | 0.4248 [0.4201, 0.4292] | 25.22 |
| jointM_T1600 | 0.0721 | 1502.2 | 1504.8 | 3 | 87455 | 77.97 | 0.4131 [0.4083, 0.4178] | 25.53 |
| teacher5 | — | 4096.0 | — | — | 65095 | 57.41 | 0.5134 [0.5073, 0.5195] | 25.65 |

## Pre-registered decisions

| Contrast | Tokens (a / b) | FID-T (a / b) | ΔLPIPS [95% CI] | (i) | (ii) | (iii) | beats |
|---|---|---|---|:-:|:-:|:-:|:-:|
| jointM_vs_temporal_T3200 | 2982.0 / 2980.3 | 30.11 / 56.11 | -0.0072 [-0.0132, -0.0012] | ✓ | ✓ | ✓ | ✓ |
| jointM_vs_joint_randomM_T3200 | 2982.0 / 2988.0 | 30.11 / 60.97 | -0.0783 [-0.0807, -0.0761] | ✓ | ✓ | ✓ | ✓ |
| jointM_vs_temporal_T2400 | 2096.7 / 2096.8 | 57.29 / 96.23 | +0.0092 [+0.0030, +0.0149] | ✗ | ✓ | ✓ | ✗ |
| jointM_vs_joint_randomM_T2400 | 2096.7 / 2106.7 | 57.29 / 90.47 | -0.0335 [-0.0360, -0.0311] | ✓ | ✓ | ✓ | ✓ |
| jointM_vs_temporal_T1600 | 1502.2 / 1504.8 | 77.97 / 123.86 | +0.0026 [-0.0008, +0.0059] | ✗ | ✓ | ✓ | ✗ |
| jointM_vs_joint_randomM_T1600 | 1502.2 / 1503.2 | 77.97 / 108.62 | -0.0117 [-0.0139, -0.0097] | ✓ | ✓ | ✓ | ✓ |

**H1′ (token-matched)**: jointM beats temporal at 1/3 budgets → **NOT SUPPORTED**

## Part B: per-image sampling time (s) by batch size

### Stage 2 arms

| Arm | LPIPS | b=1 | b=8 | b=16 | dominated at b=1 | b=8 | b=16 |
|---|---:|---:|---:|---:|---|---|---|
| teacher20 | 0.0000 | 0.498 | 0.422 | 0.419 | — | — | — |
| fine_token | 0.0652 | 0.739 | 0.640 | 0.629 | — | — | — |
| joint_random_T3200 | 0.1788 | 1.619 | 0.763 | 0.677 | teacher14, teacher20 | teacher14, teacher20 | teacher14, teacher20 |
| spatial_T3200 | 0.3025 | 0.578 | 0.457 | 0.449 | teacher10, teacher14, teacher20 | teacher10, teacher14, teacher20 | teacher10, teacher14, teacher20 |
| spatial_random_T3200 | 0.3029 | 0.578 | 0.458 | 0.449 | teacher10, teacher14, teacher20 | teacher10, teacher14, teacher20 | teacher10, teacher14, teacher20 |
| joint_T3200 | 0.1607 | 1.795 | 0.769 | 0.676 | teacher14, teacher20 | teacher14, teacher20 | teacher14, teacher20 |
| temporal_T3200 | 0.2031 | 0.486 | 0.624 | 0.626 | teacher14 | teacher14, teacher20 | teacher14, teacher20 |
| teacher14 | 0.1370 | 0.364 | 0.300 | 0.294 | — | — | — |
| joint_random_T2400 | 0.3014 | 1.301 | 0.720 | 0.663 | teacher10, teacher14, teacher20 | teacher10, teacher14, teacher20 | teacher10, teacher14, teacher20 |
| joint_T2400 | 0.2971 | 1.651 | 0.643 | 0.589 | teacher10, teacher14, teacher20 | teacher10, teacher14, teacher20 | teacher10, teacher14, teacher20 |
| spatial_T2400 | 0.3750 | 0.468 | 0.335 | 0.328 | teacher10, teacher14, teacher7 | teacher10, teacher14, teacher7 | teacher10, teacher14, teacher7 |
| spatial_random_T2400 | 0.3702 | 0.477 | 0.336 | 0.327 | teacher10, teacher14, teacher7 | teacher10, teacher14, teacher7 | teacher10, teacher14, teacher7 |
| teacher10 | 0.2269 | 0.275 | 0.216 | 0.211 | — | — | — |
| temporal_T2400 | 0.3345 | 0.473 | 0.512 | 0.614 | teacher10, teacher14 | teacher10, teacher14, teacher20 | teacher10, teacher14, teacher20 |
| joint_random_T1600 | 0.4105 | 0.970 | 0.577 | 0.522 | teacher10, teacher14, teacher20, teacher7 | teacher10, teacher14, teacher20, teacher7 | teacher10, teacher14, teacher20, teacher7 |
| temporal_T1600 | 0.4147 | 0.466 | 0.229 | 0.239 | teacher10, teacher14, teacher7 | teacher10, teacher7 | teacher10, teacher7 |
| teacher7 | 0.3534 | 0.207 | 0.153 | 0.148 | — | — | — |
| joint_T1600 | 0.4063 | 1.312 | 0.551 | 0.460 | teacher10, teacher14, teacher20, teacher7 | teacher10, teacher14, teacher20, teacher7 | teacher10, teacher14, teacher20, teacher7 |
| spatial_T1600 | 0.4116 | 0.465 | 0.211 | 0.210 | teacher10, teacher14, teacher7 | teacher7 | teacher7 |
| spatial_random_T1600 | 0.4125 | 0.465 | 0.212 | 0.210 | teacher10, teacher14, teacher7 | teacher7 | teacher7 |
| uniform4 | 0.4126 | 0.455 | 0.195 | 0.190 | teacher10, teacher14, teacher7 | teacher7 | teacher7 |
| teacher5 | 0.5131 | 0.162 | 0.110 | 0.107 | — | — | — |
| uniform8 | 0.4828 | 0.445 | 0.116 | 0.105 | teacher10, teacher14, teacher7 | **none** | **none** |

### Stage 3 arms

| Arm | LPIPS | b=1 | b=8 | b=16 | dominated at b=1 | b=8 | b=16 |
|---|---:|---:|---:|---:|---|---|---|
| teacher20 | 0.0000 | 0.503 | 0.428 | 0.421 | — | — | — |
| temporal_T3200 | 0.1965 | 0.493 | 0.636 | 0.631 | teacher14 | teacher14, teacher20 | teacher14, teacher20 |
| joint_randomM_T3200 | 0.2676 | 1.236 | 0.756 | 0.683 | teacher10, teacher14, teacher20 | teacher10, teacher14, teacher20 | teacher10, teacher14, teacher20 |
| teacher14 | 0.1395 | 0.365 | 0.300 | 0.294 | — | — | — |
| jointM_T3200 | 0.1893 | 1.496 | 0.704 | 0.631 | teacher14, teacher20 | teacher14, teacher20 | teacher14, teacher20 |
| temporal_T2400 | 0.3289 | 0.480 | 0.549 | 0.646 | teacher10, teacher14 | teacher10, teacher14, teacher20 | teacher10, teacher14, teacher20 |
| teacher10 | 0.2296 | 0.277 | 0.215 | 0.211 | — | — | — |
| joint_randomM_T2400 | 0.3716 | 1.302 | 0.681 | 0.585 | teacher10, teacher14, teacher20, teacher7 | teacher10, teacher14, teacher20, teacher7 | teacher10, teacher14, teacher20, teacher7 |
| jointM_T2400 | 0.3380 | 2.027 | 0.642 | 0.537 | teacher10, teacher14, teacher20 | teacher10, teacher14, teacher20 | teacher10, teacher14, teacher20 |
| temporal_T1600 | 0.4105 | 0.469 | 0.308 | 0.386 | teacher10, teacher14, teacher7 | teacher10, teacher14, teacher7 | teacher10, teacher14, teacher7 |
| teacher7 | 0.3513 | 0.208 | 0.153 | 0.149 | — | — | — |
| joint_randomM_T1600 | 0.4248 | 1.207 | 0.599 | 0.524 | teacher10, teacher14, teacher20, teacher7 | teacher10, teacher14, teacher20, teacher7 | teacher10, teacher14, teacher20, teacher7 |
| jointM_T1600 | 0.4131 | 1.931 | 0.558 | 0.466 | teacher10, teacher14, teacher20, teacher7 | teacher10, teacher14, teacher20, teacher7 | teacher10, teacher14, teacher20, teacher7 |
| teacher5 | 0.5134 | 0.163 | 0.111 | 0.107 | — | — | — |

