"""Stage 1: self-distil one shared MixedPatchPixArt (PixArt-alpha 1024) from the frozen teacher.

Mirrors mixed_train.py (DiT-S/256). Data: artifacts/pixart_data/train shards from pixart_data.py (teacher
DPM-Solver++ 20-step CFG-4.5 samples for COCO train captions, first ~1,000 with full trajectories); no
external images. Each batch: half real trajectory states (input latent of step s, s>=1), half final
latents re-noised at uniform t; 10% null text so the CFG branch is distilled. Targets: frozen teacher
outputs on the same input. Layouts: uniform-4 (15%), uniform-8 (15%), smooth random fields over {2,4,8},
and Eq. 3 selector masks at random thresholds on trajectory states (the layouts seen at inference).
New shards written by the (concurrent) data job are picked up every 500 steps.
"""
import argparse
import json
import math
import time

import torch
from torch.nn import functional as F

from .mixed_pixart import MixedPatchPixArt, alphas_cumprod, load_teacher, null_text
from .mixed_pixart_sample import NB, WARMUP, make_scheduler, window_scores
from .upstream import ROOT

DATA = ROOT / "artifacts/pixart_data/train"
NVAL_PROMPTS = 32  # last trajectory prompts held out for validation


class Data:
    def __init__(self):
        self.files, self.lat, self.emb, self.msk = [], [], [], []
        self.traj, self.temb, self.tmsk = [], [], []
        self.refresh()

    def refresh(self):
        new = 0
        for f in sorted(DATA.glob("shard_*.pt")):
            if f.name in self.files:
                continue
            try:
                d = torch.load(f, map_location="cpu", weights_only=False)
            except Exception:  # shard still being written
                continue
            self.files.append(f.name)
            self.lat.append(d["latents"])
            self.emb.append(d["embeds"])
            self.msk.append(d["masks"])
            if d["traj"] is not None:
                k = len(d["traj"])
                self.traj.append(d["traj"])
                self.temb.append(d["embeds"][:k])
                self.tmsk.append(d["masks"][:k])
            new += 1
        if new:
            self.L, self.E, self.M = torch.cat(self.lat), torch.cat(self.emb), torch.cat(self.msk)
            self.T, self.TE, self.TM = torch.cat(self.traj), torch.cat(self.temb), torch.cat(self.tmsk)
        return new


def smooth_layout(n, gen):
    z = torch.randn(n, 1, NB, NB, generator=gen, device="cuda")
    z = F.avg_pool2d(F.pad(z, (2, 2, 2, 2), mode="replicate"), 5, 1)
    props = torch.distributions.Dirichlet(torch.ones(3)).sample((n,)).cuda()
    q1, q2 = props[:, :1], props[:, :1] + props[:, 1:2]
    r = z.flatten(1).argsort(1).argsort(1).float() / (NB * NB - 1)
    return torch.where(r < q1, 8, torch.where(r < q2, 4, 2)).reshape(n, NB, NB)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="pixart_lora32")
    p.add_argument("--minutes", type=float, default=360)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--init", help="resume adapter (and optimizer, if saved) from this checkpoint")
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(6220)
    gen = torch.Generator("cuda").manual_seed(6220)
    folder = ROOT / "artifacts/training" / args.name
    folder.mkdir(parents=True, exist_ok=True)
    ne, nm = null_text()
    ne, nm = ne.cuda(), nm.cuda()
    model = MixedPatchPixArt(load_teacher(), rank=args.rank, grad_ckpt=True).cuda()
    step0 = 0
    init = torch.load(args.init, map_location="cpu", weights_only=True) if args.init else None
    if init is not None:
        missing, unexpected = model.load_state_dict(init["adapter"], strict=False)
        assert not unexpected and all(k.startswith("base.") for k in missing)
        step0 = init["step"]
    params = model.trainable_parameters()
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0., betas=(.9, .99))
    if init is not None and "opt" in init:
        opt.load_state_dict(init["opt"])
    ts = make_scheduler(20).timesteps.long()  # input of step s has timestep ts[s]
    ab = alphas_cumprod().cuda()
    data = Data()
    ntraj = len(data.T)
    vtr = torch.arange(ntraj - NVAL_PROMPTS, ntraj)
    # selector threshold range from pooled Eq. 3 scores on the first 64 trajectories
    pooled = []
    for s in range(4, 20):
        h = [data.T[:64, s - k].cuda().float() for k in range(1, 5)]
        sc = window_scores(h[0] - 3 * h[1] + 3 * h[2] - h[3])
        pooled += [sc[4].flatten(), sc[8].flatten()]
    pooled = torch.cat(pooled)
    tau_lo, tau_hi = pooled.quantile(.02).item(), pooled.quantile(.98).item()
    # fixed validation states (held-out trajectory prompts)
    vg = torch.Generator().manual_seed(1)
    vi = vtr[torch.randint(0, NVAL_PROMPTS, (64,), generator=vg)]
    vs = torch.randint(1, 20, (64,), generator=vg)
    val = dict(x=data.T[vi, vs - 1].cuda().to(torch.bfloat16), t=ts[vs].cuda(), e=data.TE[vi].cuda(), m=data.TM[vi].cuda())
    with torch.no_grad():
        val["target"] = torch.cat([model.teacher(val["x"][i:i + 16], val["t"][i:i + 16], val["e"][i:i + 16], val["m"][i:i + 16])
                                   for i in range(0, 64, 16)]).float()
    val["layouts"] = dict(uniform4=torch.full((64, NB, NB), 4, device="cuda"), uniform8=torch.full((64, NB, NB), 8, device="cuda"),
                          mixed=smooth_layout(64, torch.Generator("cuda").manual_seed(2)))

    @torch.no_grad()
    def validate():
        model.eval()
        out = {}
        for k, lay in val["layouts"].items():
            ls = []
            for i in range(0, 64, 16):
                sl = slice(i, i + 16)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pr = model(val["x"][sl], val["t"][sl], val["e"][sl], val["m"][sl], lay[sl]).float()
                ls.append(F.mse_loss(pr[:, :4], val["target"][sl][:, :4]).item())
            out[k] = sum(ls) / len(ls)
        model.train()
        return out

    def batch(B):
        half = B // 2
        ntr = len(data.T) - NVAL_PROMPTS
        ti = torch.randint(0, ntr, (half,), generator=gen, device="cuda").cpu()
        si = torch.randint(1, 20, (half,), generator=gen, device="cuda").cpu()
        xa = data.T[ti, si - 1].cuda()
        ta = ts[si].cuda()
        ea, ma = data.TE[ti], data.TM[ti]
        # re-noised final latents (exclude held-out validation prompts, which sit at the end of the traj block)
        xi = torch.randint(0, len(data.L), (B - half,), generator=gen, device="cuda").cpu()
        xi = torch.where((xi >= ntr) & (xi < ntr + NVAL_PROMPTS), xi - NVAL_PROMPTS, xi)
        tb = torch.randint(0, 1000, (B - half,), generator=gen, device="cuda")
        a = ab[tb][:, None, None, None]
        x0 = data.L[xi].cuda().float()
        xb = (a.sqrt() * x0 + (1 - a).sqrt() * torch.randn(x0.shape, generator=gen, device="cuda")).to(torch.bfloat16)
        x = torch.cat([xa.to(torch.bfloat16), xb])
        t = torch.cat([ta, tb])
        e = torch.cat([ea, data.E[xi]]).cuda()
        m = torch.cat([ma, data.M[xi]]).cuda()
        null = torch.rand(B, generator=gen, device="cuda") < .1
        e = torch.where(null[:, None, None], ne.expand(B, -1, -1), e)
        m = torch.where(null[:, None], nm.expand(B, -1), m)
        u = torch.rand(B, generator=gen, device="cuda")
        lay = smooth_layout(B, gen)
        lay = torch.where((u < .15)[:, None, None], 4, lay)
        lay = torch.where(((u >= .15) & (u < .3))[:, None, None], 8, lay)
        use = ((torch.rand(half, generator=gen, device="cuda") < .5) & (si.cuda() >= WARMUP + 1)).nonzero()[:, 0]
        if len(use):
            uc = use.cpu()
            h = [data.T[ti[uc], si[uc] - k].cuda().float() for k in range(1, 5)]
            sc = window_scores(h[0] - 3 * h[1] + 3 * h[2] - h[3])
            tau = torch.exp(math.log(tau_lo) + torch.rand(len(use), generator=gen, device="cuda") * math.log(tau_hi / tau_lo))[:, None, None]
            sel = torch.where(sc[8] < tau, 8, torch.where(sc[4] < tau, 4, 2))
            lay[use] = sel
        with torch.no_grad():
            target = model.teacher(x, t, e, m).float()
        return x, t, e, m, lay, target

    config = vars(args) | dict(trainable_parameters=sum(q.numel() for q in params), tau_range=[tau_lo, tau_hi],
                               val_prompts=NVAL_PROMPTS, objective="MSE(eps) + 0.1 MSE(var) vs frozen teacher, bf16 autocast")
    (folder / "config.json").write_text(json.dumps(config, indent=2))
    print(json.dumps(config), flush=True)
    log, start, step = [], time.time(), step0
    deadline = start + args.minutes * 60
    v = validate()
    log.append(dict(step=0, val=v))
    print(f"val step=0: {v}", flush=True)

    def save():
        torch.save(dict(adapter=model.adapter_state(), opt=opt.state_dict(), rank=args.rank, step=step,
                        tau_range=[tau_lo, tau_hi]), folder / "last.pt.tmp")
        (folder / "last.pt.tmp").replace(folder / "last.pt")
        (folder / "log.json").write_text(json.dumps(log, indent=2))

    model.train()
    while time.time() < deadline:
        x, t, e, m, lay, target = batch(args.batch)
        frac = (time.time() - start) / (args.minutes * 60)
        lr = args.lr * min(1, (step - step0 + 1) / 200) * (0.5 * (1 + math.cos(math.pi * min(frac, 1))) * .95 + .05)
        for g_ in opt.param_groups:
            g_["lr"] = lr
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(x, t, e, m, lay).float()
        loss = F.mse_loss(pred[:, :4], target[:, :4]) + .1 * F.mse_loss(pred[:, 4:], target[:, 4:])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.)
        opt.step()
        step += 1
        if step % 50 == 0:
            print(f"step={step} loss={loss.item():.5f} lr={lr:.2e} elapsed={time.time() - start:.0f}s shards={len(data.files)}", flush=True)
        if step % 500 == 0:
            n = data.refresh()
            v = validate()
            log.append(dict(step=step, seconds=time.time() - start, loss=loss.item(), val=v, shards=len(data.files)))
            print(f"val step={step}: {v} (+{n} shards)", flush=True)
            save()
    v = validate()
    log.append(dict(step=step, seconds=time.time() - start, val=v, shards=len(data.files)))
    save()
    print(f"done step={step} val={v}", flush=True)


if __name__ == "__main__":
    main()
