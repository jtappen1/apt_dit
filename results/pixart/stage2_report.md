# Stage 2: mixed-patch PixArt-α 1024 — matched evaluation

1000 held-out COCO val2017 captions; reference = 20-step teacher regenerated in this run. LPIPS at 512 px (95% bootstrap CI); FID-1K vs teacher images; CLIP ViT-L/14 score; executed GFLOPs (both CFG branches); batch-1 bf16 latency (20-step loop incl. selector, excl. text encoder/VAE). Pre-registration: `preregistration_stage2.md`.

| Arm | τ | Tokens/step | GFLOPs/img | FID-T | LPIPS [95% CI] | CLIP | Turnover | Latency (s) | Speedup |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| fine_token | — | 4096 | 260381 | 13.59 | 0.0652 [0.0623, 0.0682] | 26.01 | 0.000 | 0.742 | 0.68× |
| teacher20 | — | 4096 | 260381 | 0.00 | 0.0000  | 26.02 | 0.000 | 0.504 | 1.00× |
| teacher20_b8 | — | 4096 | 260381 | -0.00 | 0.0000 [0.0000, 0.0000] | 26.02 | 0.000 | 0.502 | 1.00× |
| joint_random_T3200 | 0.0494 | 3484 | 216863 | 40.30 | 0.1788 [0.1761, 0.1815] | 25.67 | 0.227 | — | — |
| spatial_T3200 | — | 3198 | 194467 | 38.57 | 0.3025 [0.2979, 0.3069] | 25.78 | 0.018 | 0.583 | 0.87× |
| spatial_random_T3200 | — | 3198 | 194467 | 40.05 | 0.3029 [0.2984, 0.3072] | 25.79 | 0.018 | — | — |
| joint_T3200 | 0.0494 | 3161 | 193788 | 25.03 | 0.1607 [0.1570, 0.1647] | 25.92 | 0.105 | 0.616 | 0.82× |
| temporal_T3200 | 0.0567 | 2962 | 187070 | 56.78 | 0.2031 [0.1953, 0.2109] | 25.52 | 0.179 | 0.506 | 1.00× |
| teacher14 | — | 4096 | 182267 | 22.16 | 0.1370 [0.1326, 0.1414] | 26.02 | 0.000 | 0.365 | 1.38× |
| joint_random_T2400 | 0.0608 | 2757 | 168201 | 69.59 | 0.3014 [0.2975, 0.3055] | 25.37 | 0.296 | — | — |
| joint_T2400 | 0.0608 | 2387 | 143342 | 48.30 | 0.2971 [0.2923, 0.3020] | 25.75 | 0.108 | 0.514 | 0.98× |
| spatial_T2400 | — | 2403 | 138296 | 49.55 | 0.3750 [0.3705, 0.3795] | 25.74 | 0.034 | 0.469 | 1.08× |
| spatial_random_T2400 | — | 2403 | 138296 | 50.02 | 0.3702 [0.3657, 0.3746] | 25.71 | 0.034 | — | — |
| teacher10 | — | 4096 | 130190 | 30.56 | 0.2269 [0.2219, 0.2318] | 25.93 | 0.000 | 0.284 | 1.77× |
| temporal_T2400 | 0.0629 | 2069 | 129566 | 100.13 | 0.3345 [0.3272, 0.3414] | 25.36 | 0.104 | 0.471 | 1.07× |
| joint_random_T1600 | 0.0713 | 1659 | 97985 | 106.52 | 0.4105 [0.4062, 0.4149] | 25.19 | 0.238 | — | — |
| temporal_T1600 | 0.0698 | 1487 | 92117 | 127.53 | 0.4147 [0.4102, 0.4196] | 25.23 | 0.065 | 0.478 | 1.06× |
| teacher7 | — | 4096 | 91133 | 40.13 | 0.3534 [0.3478, 0.3589] | 25.99 | 0.000 | 0.214 | 2.36× |
| joint_T1600 | 0.0713 | 1553 | 90598 | 78.40 | 0.4063 [0.4017, 0.4110] | 25.52 | 0.120 | 0.480 | 1.05× |
| spatial_T1600 | — | 1597 | 89240 | 54.98 | 0.4116 [0.4072, 0.4163] | 25.88 | 0.050 | 0.466 | 1.08× |
| spatial_random_T1600 | — | 1597 | 89240 | 55.48 | 0.4125 [0.4082, 0.4170] | 25.87 | 0.050 | — | — |
| uniform4 | — | 1485 | 83035 | 55.44 | 0.4126 [0.4081, 0.4172] | 25.90 | 0.053 | 0.465 | 1.08× |
| teacher5 | — | 4096 | 65095 | 59.06 | 0.5131 [0.5075, 0.5185] | 25.50 | 0.000 | 0.163 | 3.09× |
| uniform8 | — | 832 | 49964 | 129.52 | 0.4828 [0.4786, 0.4870] | 25.15 | 0.053 | 0.451 | 1.12× |

## Pre-registered decisions

| Contrast | Tokens (a / b) | FID-T (a / b) | ΔLPIPS [95% CI] | (i) | (ii) | (iii) | beats |
|---|---|---|---|:-:|:-:|:-:|:-:|
| joint_vs_temporal_T3200 | 3161 / 2962 | 25.03 / 56.78 | -0.0424 [-0.0485, -0.0363] | ✓ | ✓ | ✗ | ✗ |
| joint_vs_joint_random_T3200 | 3161 / 3484 | 25.03 / 40.30 | -0.0181 [-0.0202, -0.0158] | ✓ | ✓ | ✓ | ✓ |
| spatial_vs_spatial_random_T3200 | 3198 / 3198 | 38.57 / 40.05 | -0.0004 [-0.0038, +0.0031] | ✗ | ✓ | ✓ | ✗ |
| joint_vs_temporal_T2400 | 2387 / 2069 | 48.30 / 100.13 | -0.0374 [-0.0428, -0.0319] | ✓ | ✓ | ✗ | ✗ |
| joint_vs_joint_random_T2400 | 2387 / 2757 | 48.30 / 69.59 | -0.0043 [-0.0066, -0.0022] | ✓ | ✓ | ✓ | ✓ |
| spatial_vs_spatial_random_T2400 | 2403 / 2403 | 49.55 / 50.02 | +0.0048 [+0.0017, +0.0078] | ✗ | ✓ | ✓ | ✗ |
| joint_vs_temporal_T1600 | 1553 / 1487 | 78.40 / 127.53 | -0.0084 [-0.0114, -0.0056] | ✓ | ✓ | ✗ | ✗ |
| joint_vs_joint_random_T1600 | 1553 / 1659 | 78.40 / 106.52 | -0.0042 [-0.0063, -0.0021] | ✓ | ✓ | ✓ | ✓ |
| spatial_vs_spatial_random_T1600 | 1597 / 1597 | 54.98 / 55.48 | -0.0009 [-0.0026, +0.0009] | ✗ | ✓ | ✓ | ✗ |

**H1 at 1024 px** (joint beats temporal at ≥ 2 of 3 budgets): 0/3 → **NOT SUPPORTED**

## Fewer-steps dominance

| Adapted arm | dominated by (latency & LPIPS) | dominated by (GFLOPs & LPIPS) |
|---|---|---|
| joint_T1600 | teacher10, teacher14, teacher7 | none |
| joint_T2400 | teacher10, teacher14, teacher20 | teacher10 |
| joint_T3200 | teacher14, teacher20 | teacher14 |
| joint_random_T1600 | none | teacher7 |
| joint_random_T2400 | none | teacher10 |
| joint_random_T3200 | none | teacher14 |
| spatial_T1600 | teacher10, teacher14, teacher7 | none |
| spatial_T2400 | teacher10, teacher14, teacher7 | teacher10, teacher7 |
| spatial_T3200 | teacher10, teacher14, teacher20 | teacher10, teacher14 |
| spatial_random_T1600 | none | none |
| spatial_random_T2400 | none | teacher10, teacher7 |
| spatial_random_T3200 | none | teacher10, teacher14 |
| temporal_T1600 | teacher10, teacher14, teacher7 | teacher7 |
| temporal_T2400 | teacher10, teacher14 | none |
| temporal_T3200 | teacher14, teacher20 | teacher14 |
| uniform4 | teacher10, teacher14, teacher7 | none |
| uniform8 | teacher10, teacher14, teacher7 | none |
