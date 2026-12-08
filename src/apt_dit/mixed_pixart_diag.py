"""EXPLORATORY diagnostic (not pre-registered): why did joint not beat temporal at matched tokens?

Teacher-forced one-step error. On the 20-step teacher trajectory of each prompt, at every step s >= 3, compare the
adapter's CFG-combined eps against the teacher's eps (MSE, 4 channels) for:
  uniform layouts            256 (all p8) / 1024 (all p4) / 4096 via the token path (bf16 floor). These are the only
                             per-step choices temporal has, so mixing them across images gives the
                             "temporal frontier": linear interpolation of uniform errors at a token count K.
  mixed layouts at K tokens  placed by  delta3 (the selector's score) | oracle (per-block error of the uniform-p4 / p8
                             prediction, measured against the teacher) | random.
                             schemes: "extreme" p2/p8 mix at any K; "adjacent" p4/p8 (K<1024) or p2/p4 (K>1024).
Reading: oracle-mixed above the temporal frontier means coarse/fine boundaries cost the adapter more than smart placement
gains (adapter bottleneck). Oracle below but delta3 not means the selector is the bottleneck.
Prompts: eval-split 4776-4903 (leftover calibration captions; the fresh 2000-4743 stay untouched).
"""
import json

import numpy as np
import torch

from .mixed_eval import boot_ci
from .mixed_pixart import null_text
from .mixed_pixart_eval import OUT, eval_data, jdump, load_model
from .mixed_pixart_sample import NB, WARMUP, initial_noise, make_scheduler, window_scores

IDX = list(range(4776, 4904))
B = 16
CFG = 4.5
KS = (448, 640, 832, 1024, 1600, 2400, 3200)


def block_err(eps, ref):
    e = (eps.float() - ref.float()).square().mean(1)  # B,128,128
    return e.reshape(len(e), NB, 8, NB, 8).mean((2, 4))


def mixed(score, K, scheme):
    """Lower score => coarsened first. Returns layout [B,16,16] long."""
    n, flat = NB * NB, torch.full((len(score), NB * NB), 2, dtype=torch.long, device=score.device)
    rank = score.flatten(1).argsort(1).argsort(1)  # 0 = lowest score
    if scheme == "extreme":
        n2 = int(round((K - 256) / 15))
        flat[:] = 8
        flat[rank >= n - n2] = 2
    elif K < 1024:
        n8 = int(round((1024 - K) / 3))
        flat[:] = 4
        flat[rank < n8] = 8
    else:
        n4 = int(round((4096 - K) / 12))
        flat[rank < n4] = 4
    return flat.reshape(-1, NB, NB)


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    model, _ = load_model()
    data = eval_data()
    ne, nm = (t.cuda() for t in null_text())
    sched_ts = make_scheduler(20).timesteps
    res = {}  # key -> list of [B, steps] tensors
    toks = {}
    gen = torch.Generator("cuda").manual_seed(4776)

    def add(key, err, tok):
        res.setdefault(key, []).append(err)
        toks.setdefault(key, []).append(tok)

    for b0 in range(0, len(IDX), B):
        ix = IDX[b0:b0 + B]
        n = len(ix)
        enc = torch.cat([ne.expand(n, -1, -1), data["embeds"][ix].cuda()]).to(torch.bfloat16)
        msk = torch.cat([nm.expand(n, -1), data["masks"][ix].cuda()])
        # teacher trajectory, exactly as the fine arm of the sampler
        sched = make_scheduler(20)
        x = initial_noise([data["seeds"][j] for j in ix])
        X = [x]
        with torch.no_grad():
            for t in sched.timesteps:
                out = model.teacher(torch.cat([x, x]), t.expand(2 * n), enc, msk).to(torch.bfloat16)
                un, co = out.chunk(2)
                x = sched.step((un + CFG * (co - un))[:, :4], t, x, return_dict=False)[0]
                X.append(x)
        step_errs = {}
        for s in range(WARMUP, 20):
            xs, t = X[s], sched_ts[s]
            tin = t.expand(2 * n)

            @torch.no_grad()
            def eps_of(layout=None, force=False, teacher=False):
                if teacher:
                    out = model.teacher(torch.cat([xs, xs]), tin, enc, msk)
                else:
                    out = model(torch.cat([xs, xs]), tin, enc, msk, torch.cat([layout, layout]), force=force)
                un, co = out.to(torch.bfloat16).chunk(2)
                return (un + CFG * (co - un))[:, :4]

            ref = eps_of(teacher=True)
            full = lambda p: torch.full((n, NB, NB), p, dtype=torch.long, device="cuda")  # noqa: E731
            e = {}
            e["uniform_4096"] = block_err(eps_of(full(2), force=True), ref)
            e4 = block_err(eps_of(full(4)), ref)
            e8 = block_err(eps_of(full(8)), ref)
            e["uniform_1024"], e["uniform_256"] = e4, e8
            d = (X[s].float() - 3 * X[s - 1].float() + 3 * X[s - 2].float() - X[s - 3].float())
            sc = window_scores(d)
            for K in KS:
                for scheme in ("extreme", "adjacent"):
                    if scheme == "adjacent" and K == 1024:
                        continue  # identical to uniform p4
                    if scheme == "extreme" or K < 1024:
                        s_d, s_o = sc[8], e8
                    else:
                        s_d, s_o = sc[4], e4
                    for place, score in (("delta3", s_d), ("oracle", s_o),
                                         ("random", torch.rand(n, NB, NB, generator=gen, device="cuda"))):
                        lay = mixed(score, K, scheme)
                        key = f"{scheme}_{place}_{K}"
                        e[key] = block_err(eps_of(lay), ref)
                        step_errs.setdefault(key + "#tok", []).append((64 // lay.square()).flatten(1).sum(1).float().cpu())
            for k, v in e.items():
                step_errs.setdefault(k, []).append(v.mean((1, 2)).cpu())
        for k, v in step_errs.items():
            if k.endswith("#tok"):
                continue
            add(k, torch.stack(v, 1), torch.stack(step_errs[k + "#tok"], 1) if k + "#tok" in step_errs else None)
        print(f"batch {b0 // B + 1}/{len(IDX) // B} done", flush=True)

    E = {k: torch.cat(v) for k, v in res.items()}  # prompts x steps
    torch.save(dict(errors=E, idx=IDX, ks=KS), OUT / "diag_onestep.pt")

    def frontier(K):  # temporal: mix uniform choices across images/steps
        u = {256: E["uniform_256"], 1024: E["uniform_1024"], 4096: E["uniform_4096"]}
        lo, hi = (256, 1024) if K <= 1024 else (1024, 4096)
        w = (K - lo) / (hi - lo)
        return (1 - w) * u[lo] + w * u[hi]

    rows = {}
    for K in KS:
        fr = frontier(K)
        for scheme in ("extreme", "adjacent"):
            for place in ("delta3", "oracle", "random"):
                key = f"{scheme}_{place}_{K}"
                if key not in E:
                    continue
                rel = (E[key] / fr).mean(1) - 1  # per prompt, mean over steps of relative excess error
                rows[key] = dict(K=K, scheme=scheme, place=place, err=E[key].mean().item(), frontier=fr.mean().item(),
                                 rel_vs_frontier=rel.mean().item(), ci=boot_ci(rel.numpy()),
                                 early=(E[key][:, :6] / fr[:, :6]).mean().item() - 1,
                                 late=(E[key][:, -6:] / fr[:, -6:]).mean().item() - 1)
    uni = {k: E[k].mean().item() for k in ("uniform_256", "uniform_1024", "uniform_4096")}
    jdump(OUT / "diag_onestep.json", dict(uniform=uni, rows=rows, prompts=[IDX[0], IDX[-1]],
                                          note="EXPLORATORY; teacher-forced one-step CFG eps MSE"))
    L = ["# Exploratory diagnostic: teacher-forced one-step error, mixed vs uniform layouts", "",
         f"Prompts eval-split {IDX[0]}-{IDX[-1]} ({len(IDX)}), steps {WARMUP}-19 of the 20-step teacher trajectory. "
         "Error = MSE of CFG-combined eps vs teacher. 'Frontier' = what temporal can reach at K tokens by mixing uniform "
         "layouts (linear interpolation of uniform errors). rel = mean over prompts of (mixed / frontier − 1); "
         "< 0 means mixed beats temporal at the same tokens.", "",
         "Uniform: " + ", ".join(f"{k} = {v:.5f}" for k, v in uni.items()), "",
         "| K | scheme | placement | error | frontier | rel vs frontier [95% CI] | rel early steps | rel late steps |",
         "|---:|---|---|---:|---:|---|---:|---:|"]
    for k, r in rows.items():
        L.append(f"| {r['K']} | {r['scheme']} | {r['place']} | {r['err']:.5f} | {r['frontier']:.5f} | "
                 f"{r['rel_vs_frontier']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}] | {r['early']:+.3f} | {r['late']:+.3f} |")
    (OUT / "diag_onestep.md").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()
