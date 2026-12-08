"""Sampling for the shared mixed-patch PixArt-alpha 1024 (Stage 2).

Mirrors PixArtAlphaPipeline exactly for the teacher arm: bf16 latents drawn per seed with a CUDA
generator, DPM-Solver++(2M) from the pipeline's scheduler config, CFG 4.5 on [uncond; cond] with the
empty-prompt T5 embedding, guidance applied to all 8 channels and the eps half kept.

Arms (same meaning as the DiT-S/256 study, mixed_sample.py):
  fine (teacher, any step count) | uniform4/8 | temporal | spatial | spatial_random | joint | joint_random
Blocks: 16x16 blocks of 8x8 latent cells. Delta^3 needs four latents: the first 3 steps run all-fine.
"""
import torch
from diffusers import DPMSolverMultistepScheduler

from .mixed_pixart import REPO, tokens_for

WARMUP = 3
NB = 16          # blocks per side
FINE = 4096
SELECTOR = None  # set to a LearnedScores instance for *_learned arms (mixed_pixart_selector.py)


def make_scheduler(steps):
    s = DPMSolverMultistepScheduler.from_pretrained(REPO, subfolder="scheduler")
    s.set_timesteps(steps, device="cuda")
    return s


def initial_noise(seeds):
    return torch.cat([torch.randn((1, 4, 128, 128), generator=torch.Generator("cuda").manual_seed(int(s)),
                                  device="cuda", dtype=torch.bfloat16) for s in seeds])


def window_scores(delta, rho=0.75):
    """Per-block scores s^(p), p in (4,8): [B,16,16]. Std of Delta^3 in each p x p window, mean over
    channels, rho-quantile over the block's windows."""
    out = {}
    for p in (4, 8):
        w = delta.unfold(2, p, p).unfold(3, p, p)
        s = w.std(dim=(-2, -1), unbiased=False).mean(1)  # B, n, n
        per = 8 // p
        s = s.reshape(-1, NB, per, NB, per).permute(0, 1, 3, 2, 4).flatten(3)
        out[p] = s.quantile(rho, dim=-1) if per > 1 else s[..., 0]
    return out


def choose(scores, tau):
    lay = torch.full_like(scores[4], 2, dtype=torch.long)
    lay = torch.where(scores[4] < tau, 4, lay)
    return torch.where(scores[8] < tau, 8, lay)


def budget_layout(score, target_mean, steps):
    """Coarsen lowest-score blocks (p=4 first, then p=8) so the trajectory mean incl. warmup hits target."""
    nb = NB * NB
    T = (steps * target_mean - WARMUP * FINE) / (steps - WARMUP)
    if T >= nb * 4:
        a, b = 0, int(round((FINE - T) / 12))
    else:
        a = int(round((nb * 4 - T) / 3))
        b = nb - a
    a = max(0, min(nb, a))
    b = max(0, min(nb - a, b))
    order = score.flatten(1).argsort(1)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(nb, device=score.device).expand_as(order))
    flat = torch.full((len(score), nb), 2, dtype=torch.long, device=score.device)
    flat = torch.where(rank < a + b, 4, flat)
    flat = torch.where(rank < a, 8, flat)
    return flat.reshape(-1, NB, NB)


def permute_blocks(layout, gen):
    b = len(layout)
    perm = torch.argsort(torch.rand(b, NB * NB, generator=gen, device=layout.device), dim=1)
    return layout.flatten(1).gather(1, perm).reshape(b, NB, NB)


@torch.no_grad()
def sample(model, seeds, enc, mask, null_enc, null_mask, *, arm="fine", steps=20, cfg=4.5, tau=None,
           target=None, random_seed=0, autocast=False, gate=None):
    """Return final latents [B,4,128,128] (bf16) and stats (tokens per step, mask turnover)."""
    B = len(seeds)
    x = initial_noise(seeds)
    sched = make_scheduler(steps)
    gen = torch.Generator("cuda").manual_seed(10_000 + random_seed)
    enc_in = torch.cat([null_enc.expand(B, -1, -1), enc]).to(torch.bfloat16)
    mask_in = torch.cat([null_mask.expand(B, -1), mask])
    hist, fixed, prev = [x.float()], None, None
    toks, turn = [], []
    for i, t in enumerate(sched.timesteps):
        layout = torch.full((B, NB, NB), 2, dtype=torch.long, device="cuda")
        if arm not in ("fine", "fine_token") and i >= WARMUP:
            if arm in ("uniform4", "uniform8"):
                layout[:] = int(arm[-1])
            else:
                if arm.endswith("_learned"):  # Stage 5: predicted per-block error replaces the Δ³ window score
                    sc = SELECTOR(hist, t)
                    arm_ = arm.removesuffix("_learned")
                else:
                    d = hist[-1] - 3 * hist[-2] + 3 * hist[-3] - hist[-4]
                    sc = window_scores(d)
                    arm_ = arm
                if arm_ == "temporal":
                    layout = choose({p: s.flatten(1).mean(1)[:, None, None].expand(-1, NB, NB) for p, s in sc.items()}, tau)
                elif arm_ in ("spatial", "spatial_random"):
                    if fixed is None:
                        fixed = budget_layout(sc[8], target, steps)
                        if arm == "spatial_random":
                            fixed = permute_blocks(fixed, gen)
                    layout = fixed
                elif arm_ == "gated":  # Stage 4: temporal rule before `gate`, joint rule from `gate` on (same tau)
                    if i < gate:
                        layout = choose({p: s.flatten(1).mean(1)[:, None, None].expand(-1, NB, NB) for p, s in sc.items()}, tau)
                    else:
                        layout = choose(sc, tau)
                elif arm_ in ("joint", "joint_random"):
                    layout = choose(sc, tau)
                    if arm_ == "joint_random":
                        layout = permute_blocks(layout, gen)
                else:
                    raise ValueError(arm)
        xin = torch.cat([x, x])
        tin = t.expand(2 * B)
        if arm == "fine":  # pure bf16, exactly as the pipeline
            out = model.teacher(xin, tin, enc_in, mask_in)
        else:  # autocast only needed while adapter weights are fp32 (training previews)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
                out = model(xin, tin, enc_in, mask_in, torch.cat([layout, layout]), force=arm == "fine_token")
        out = out.to(torch.bfloat16)
        un, co = out.chunk(2)
        eps = (un + cfg * (co - un))[:, :4]
        x = sched.step(eps, t, x, return_dict=False)[0]
        hist.append(x.float())
        if len(hist) > 4:
            hist.pop(0)
        toks.append(tokens_for(layout).float())
        if prev is not None:
            turn.append((layout != prev).float().mean().item())
        prev = layout
    return x, dict(tokens=torch.stack(toks, 1).cpu(), turnover=turn)
