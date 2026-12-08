"""Learned patch-size selector for mixed-patch PixArt-α (Stage 5, option 2 of the H1 follow-up).

A small CNN predicts, for each 16x16 block and each coarse size p in {4, 8}, the adapter's one-step error if the whole
image were tokenized at p (the oracle score of `mixed_pixart_diag.py`), from cheap features only: Δ³ of the last four
latents, the current latent, the window scores and the timestep. No extra transformer pass at inference.

  targets    teacher-forced oracle errors on TRAINING-set trajectories (first 1,008 train prompts, steps 3-19)
  train      fit the CNN (last 64 trajectory prompts held out) and report ranking quality vs Δ³
  calibrate  τ grid for temporal_learned / gated_learned on calibration captions 4,744-4,775 (tokens only)
Test prompts are never touched here.
"""
import argparse
import json
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .mixed_pixart import null_text
from .mixed_pixart_eval import CAL, OUT, eval_data, jdump, load_model, run
from .mixed_pixart_sample import NB, WARMUP, initial_noise, make_scheduler, window_scores
from .upstream import ROOT

TRAIN = ROOT / "artifacts/pixart_data/train"
SEL = ROOT / "artifacts/training/pixart_selector"
CFG = 4.5
NHOLD = 64


def block_err(eps, ref):
    e = (eps.float() - ref.float()).square().mean(1)
    return e.reshape(len(e), NB, 8, NB, 8).mean((2, 4))


def load_traj():
    T, E, M, S = [], [], [], []
    for f in sorted(TRAIN.glob("shard_*.pt")):
        d = torch.load(f, map_location="cpu", weights_only=False)
        if d["traj"] is None:
            break
        k = len(d["traj"])
        T.append(d["traj"])
        E.append(d["embeds"][:k])
        M.append(d["masks"][:k])
        S += d["seeds"][:k]
    return torch.cat(T), torch.cat(E), torch.cat(M), S


def states(T, noise, i, s):
    """Input latent of step s for trajectory rows i (state after step s-1; step 0 input = initial noise)."""
    return noise if s == 0 else T[i, s - 1].cuda().float()


def features(h0, h1, h2, h3):
    """h0 = current input latent, h1..h3 = previous ones. Returns Δ³ and the window scores."""
    d = h0 - 3 * h1 + 3 * h2 - h3
    return d, window_scores(d)


class Selector(nn.Module):
    def __init__(self, ch=64):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(8, 32, 3, 2, 1), nn.SiLU(), nn.Conv2d(32, 64, 3, 2, 1), nn.SiLU(),
                                 nn.Conv2d(64, ch, 3, 2, 1))
        self.temb = nn.Sequential(nn.Linear(64, ch), nn.SiLU(), nn.Linear(ch, 2 * ch))
        self.head = nn.Sequential(nn.SiLU(), nn.Conv2d(ch + 2, ch, 3, 1, 1), nn.SiLU(), nn.Conv2d(ch, ch, 3, 1, 1),
                                  nn.SiLU(), nn.Conv2d(ch, 2, 1))

    @staticmethod
    def tfeat(t):
        f = torch.exp(-math.log(1e4) * torch.arange(32, device=t.device) / 32)
        a = t.float()[:, None] * f[None]
        return torch.cat([a.sin(), a.cos()], 1)

    def forward(self, d, x, t, sc4, sc8):
        nd = d / (d.flatten(1).std(1)[:, None, None, None] + 1e-6)
        h = self.enc(torch.cat([nd, x], 1))
        sc, sh = self.temb(self.tfeat(t)).chunk(2, 1)
        h = h * (1 + sc[:, :, None, None]) + sh[:, :, None, None]
        out = self.head(torch.cat([h, sc4.clamp_min(1e-6).log()[:, None], sc8.clamp_min(1e-6).log()[:, None]], 1))
        return out  # [B,2,16,16] = log e4, log e8


class LearnedScores:
    """Callable used by the sampler: hist (list of float latents, last = current) and t -> {4: e4, 8: e8}."""

    def __init__(self, path=None):
        st = torch.load(path or SEL / "selector.pt", map_location="cpu", weights_only=True)
        self.net = Selector(st["ch"]).cuda().eval()
        self.net.load_state_dict(st["state"])

    @torch.no_grad()
    def __call__(self, hist, t):
        h0, h1, h2, h3 = hist[-1], hist[-2], hist[-3], hist[-4]
        d, sc = features(h0, h1, h2, h3)
        out = self.net(d, h0, t.expand(len(h0)), sc[4], sc[8]).float().exp()
        return {4: out[:, 0], 8: out[:, 1]}


@torch.no_grad()
def targets(args):
    model, _ = load_model()
    ne, nm = (t.cuda() for t in null_text())
    T, E, M, S = load_traj()
    N = len(T)
    ts = make_scheduler(20).timesteps
    E4 = torch.zeros(N, 20, NB, NB)
    E8 = torch.zeros(N, 20, NB, NB)
    B = 16
    for i0 in range(0, N, B):
        ix = torch.arange(i0, min(i0 + B, N))
        n = len(ix)
        noise = initial_noise([S[j] for j in ix.tolist()]).float()
        enc = torch.cat([ne.expand(n, -1, -1), E[ix].cuda()]).to(torch.bfloat16)
        msk = torch.cat([nm.expand(n, -1), M[ix].cuda()])
        for s in range(WARMUP, 20):
            xs = states(T, noise, ix, s).to(torch.bfloat16)
            tin = ts[s].expand(2 * n)

            def eps(layout=None, teacher=False):
                xx = torch.cat([xs, xs])
                out = model.teacher(xx, tin, enc, msk) if teacher else model(xx, tin, enc, msk, torch.cat([layout, layout]))
                un, co = out.to(torch.bfloat16).chunk(2)
                return (un + CFG * (co - un))[:, :4]
            ref = eps(teacher=True)
            for p, store in ((4, E4), (8, E8)):
                store[ix, s] = block_err(eps(torch.full((n, NB, NB), p, dtype=torch.long, device="cuda")), ref).cpu()
        if i0 % (B * 10) == 0:
            print(f"targets {i0 + n}/{N}", flush=True)
    SEL.mkdir(parents=True, exist_ok=True)
    torch.save(dict(E4=E4, E8=E8, n=N), SEL / "targets.pt")
    print("saved targets", flush=True)


def spearman(a, b):
    ra = a.flatten(1).argsort(1).argsort(1).float()
    rb = b.flatten(1).argsort(1).argsort(1).float()
    ra, rb = ra - ra.mean(1, keepdim=True), rb - rb.mean(1, keepdim=True)
    return ((ra * rb).sum(1) / (ra.norm(dim=1) * rb.norm(dim=1))).cpu()


def train(args):
    torch.manual_seed(0)
    T, _, _, S = load_traj()
    tg = torch.load(SEL / "targets.pt", weights_only=True)
    E4, E8 = tg["E4"], tg["E8"]
    N = len(T)
    ts = make_scheduler(20).timesteps
    tr, va = torch.arange(0, N - NHOLD), torch.arange(N - NHOLD, N)
    noise_cache = {}

    def batch(rows, steps):
        X0 = []
        hs = [[], [], [], []]
        for i, s in zip(rows.tolist(), steps.tolist()):
            if s - 3 == 0 and i not in noise_cache:
                noise_cache[i] = initial_noise([S[i]]).float().cpu()
            for k in range(4):
                hs[k].append(noise_cache[i].cuda() if s - k == 0 else T[i, s - k - 1][None].cuda().float())
        h = [torch.cat(x) for x in hs]
        d, sc = features(*h)
        y = torch.stack([E4[rows, steps], E8[rows, steps]], 1).cuda().clamp_min(1e-6).log()
        return d, h[0], ts[steps].cuda(), sc[4], sc[8], y

    net = Selector(args.ch).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(0)
    for it in range(args.steps):
        rows = tr[torch.randint(0, len(tr), (args.batch,), generator=gen)]
        steps = torch.randint(WARMUP, 20, (args.batch,), generator=gen)
        d, x, t, s4, s8, y = batch(rows, steps)
        for g in opt.param_groups:
            g["lr"] = 1e-3 * 0.5 * (1 + math.cos(math.pi * it / args.steps))
        loss = F.mse_loss(net(d, x, t, s4, s8), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 500 == 0:
            print(f"it={it} loss={loss.item():.4f}", flush=True)
    # validation on held-out trajectory prompts
    net.eval()
    res = {"learned": {4: [], 8: []}, "delta3": {4: [], 8: []}}
    vl = []
    with torch.no_grad():
        for s in range(WARMUP, 20):
            for i0 in range(0, NHOLD, 16):
                rows = va[i0:i0 + 16]
                d, x, t, s4, s8, y = batch(rows, torch.full((len(rows),), s))
                pr = net(d, x, t, s4, s8)
                vl.append(F.mse_loss(pr, y).item())
                for j, p in enumerate((4, 8)):
                    res["learned"][p].append(spearman(pr[:, j], y[:, j]))
                    res["delta3"][p].append(spearman((s4, s8)[j], y[:, j]))
    summ = dict(val_mse_log=float(np.mean(vl)), **{f"spearman_{k}_p{p}": torch.cat(v[p]).mean().item()
                                                    for k, v in res.items() for p in (4, 8)})
    SEL.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=net.state_dict(), ch=args.ch, steps=args.steps, val=summ), SEL / "selector.pt")
    jdump(OUT / "selector_validation.json", summ)
    print(json.dumps(summ, indent=2), flush=True)


def calibrate(args):
    from . import mixed_pixart_sample as smp
    smp.SELECTOR = LearnedScores()
    model, _ = load_model()
    data = eval_data()
    ne, nm = (t.cuda() for t in null_text())
    idx = list(CAL)
    taus = np.exp(np.linspace(math.log(1e-3), math.log(0.3), 24)).tolist()
    table = {}
    for arm, extra in (("temporal_learned", {}), ("gated_learned", dict(gate=10))):
        table[arm] = []
        for tau in taus:
            _, tok, _ = run(model, data, idx, dict(arm=arm, tau=tau, **extra), ne=ne, nm=nm)
            table[arm].append(dict(tau=tau, tokens=tok.float().mean().item()))
            print(arm, f"tau={tau:.5f} tokens={table[arm][-1]['tokens']:.1f}", flush=True)
    jdump(OUT / "calibration_learned.json", table)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["targets", "train", "calibrate"])
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--ch", type=int, default=64)
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    dict(targets=targets, train=train, calibrate=calibrate)[args.cmd](args)


if __name__ == "__main__":
    main()
