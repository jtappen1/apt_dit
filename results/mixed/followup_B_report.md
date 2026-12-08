# Follow-up B: oracle placement (B1 stop/go), pre-registered

2,000 fresh images (seed offset 950000). Each image's priority is its **measured** single-block p=8 damage (oracle, not causal).
Oracle and random arms use the same per-image/per-step multiset of patch sizes, so token counts match and only placement differs.
LPIPS vs the 50-step teacher on all 2,000 images; 95% paired bootstrap CIs. B200, job 11053974.

| Budget | Arm | Mean tokens | LPIPS |
|---|---|---:|---:|
| 100 | joint (Δ³) | 101.1 | 0.4280 |
| 100 | joint random | 101.4 | 0.4290 |
| 100 | joint oracle | 101.2 | 0.4249 |
| 100 | spatial random | 98.1 | 0.4263 |
| 100 | spatial oracle | 98.1 | 0.4154 |
| 70 | joint (Δ³) | 71.4 | 0.4877 |
| 70 | joint random | 72.0 | 0.4866 |
| 70 | joint oracle | 71.5 | 0.4856 |
| 70 | spatial random | 69.9 | 0.4621 |
| 70 | spatial oracle | 69.9 | 0.4523 |

| Contrast | Δ LPIPS | 95% CI |
|---|---:|---|
| joint oracle − joint random, T100 | −0.0041 | [−0.0047, −0.0036] |
| spatial oracle − spatial random, T100 | −0.0108 | [−0.0129, −0.0088] |
| joint oracle − joint random, T70 | −0.0009 | [−0.0013, −0.0006] |
| spatial oracle − spatial random, T70 | −0.0099 | [−0.0118, −0.0080] |
| joint (Δ³) − joint random, T100 | −0.0010 | [−0.0016, −0.0005] |
| joint (Δ³) − joint random, T70 | +0.0011 | [+0.0008, +0.0014] |

**Pre-registered gate:** Go iff some oracle arm beats its random arm with CI upper bound < −0.01.
Best case: spatial oracle at T100, CI upper −0.0088 → **No-go.** The learned selector (B2) was not built, per the stop rule.

**Interpretation.** Even *perfect* knowledge of which blocks are cheapest to coarsen improves fidelity by at most ~0.01 LPIPS
(~2.5% of the ~0.42 gap to the teacher), and by under 0.005 for the joint schedule. Placement has little headroom on DiT-S/256:
the weak selectors are not the bottleneck; the near-uniform cost of coarsening any block is (cf. allocation-gap damage spread).
