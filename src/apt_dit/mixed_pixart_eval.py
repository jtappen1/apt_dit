"""Stage 2 evaluation for the shared mixed-patch PixArt-alpha 1024 (see results/pixart/preregistration_stage2.md).

  calibrate   tau grid for temporal / joint on 32 calibration captions (eval split 4744-4999)
  sweep       sample the 1,000 evaluation captions for a list of arms; per-arm latents, tokens, LPIPS (512 px) vs
              the 20-step teacher, Inception features, CLIP scores
  flops       executed FLOPs per CFG step vs token count (torch.utils.flop_counter)
  latency     batch-1 bf16 sampling latency per arm (20-step loop incl. selector; excl. text encoder and VAE)
  report      tables, paired bootstrap contrasts, pre-registered decisions
"""
import argparse
import json
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from .mixed_eval import Inception, boot_ci, fid, stats_of, tau_for
from .mixed_pixart import MixedPatchPixArt, load_teacher, null_text
from .mixed_pixart_sample import NB, WARMUP, sample
from .upstream import ROOT

OUT = ROOT / "results/pixart"
ART = ROOT / "artifacts/pixart_eval"
CKPT = ROOT / "artifacts/training/pixart_lora32/last.pt"
EVAL = ROOT / "artifacts/pixart_data/eval"
N_EVAL = 1000
CAL = range(4744, 4776)
BUDGETS = (3200, 2400, 1600)
TEACHER_STEPS = (20, 14, 10, 7, 5)


def jdump(path, d):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(d, indent=2))


def eval_data():
    shards = sorted(EVAL.glob("shard_*.pt"))
    ds = [torch.load(f, map_location="cpu", weights_only=False) for f in shards]
    return dict(prompts=sum((d["prompts"] for d in ds), []), seeds=sum((d["seeds"] for d in ds), []),
                embeds=torch.cat([d["embeds"] for d in ds]), masks=torch.cat([d["masks"] for d in ds]))


def load_model(ckpt=None):
    ckpt = ckpt or CKPT
    st = torch.load(ckpt, map_location="cpu", weights_only=True)
    m = MixedPatchPixArt(load_teacher(), rank=st["rank"], grad_ckpt=False)
    missing, unexpected = m.load_state_dict(st["adapter"], strict=False)
    assert not unexpected and all(k.startswith("base.") for k in missing), (unexpected, missing[:5])
    return m.cuda().to(torch.bfloat16).eval(), st


def arm_specs(cal=None):
    specs = {f"teacher{k}": dict(arm="fine", steps=k) for k in TEACHER_STEPS}
    specs["fine_token"] = dict(arm="fine_token")
    specs["teacher20_b8"] = dict(arm="fine", steps=20, batch=8)  # teacher re-run at another batch size: bf16 floor
    specs["uniform4"] = dict(arm="uniform4")
    specs["uniform8"] = dict(arm="uniform8")
    for T in BUDGETS:
        for a in ("temporal", "joint", "joint_random"):
            if cal is not None:
                specs[f"{a}_T{T}"] = dict(arm=a, tau=tau_for(cal["temporal" if a == "temporal" else "joint"], T))
        specs[f"spatial_T{T}"] = dict(arm="spatial", target=T)
        specs[f"spatial_random_T{T}"] = dict(arm="spatial_random", target=T)
    return specs


def run(model, data, idx, spec, batch=16, ne=None, nm=None):
    batch = spec.get("batch", batch)
    lats, toks, turn = [], [], []
    for i in range(0, len(idx), batch):
        b = idx[i:i + batch]
        kw = {k: v for k, v in spec.items() if k not in ("arm", "batch")}
        x, st = sample(model, [data["seeds"][j] for j in b], data["embeds"][b].cuda(), data["masks"][b].cuda(),
                       ne, nm, arm=spec["arm"], random_seed=i, **kw)
        lats.append(x.cpu())
        toks.append(st["tokens"])
        turn += st["turnover"]
    return torch.cat(lats), torch.cat(toks), turn


# ---------------------------------------------------------------- calibrate
def calibrate(args):
    model, _ = load_model()
    data = eval_data()
    ne, nm = (t.cuda() for t in null_text())
    idx = list(CAL)
    taus = np.exp(np.linspace(math.log(0.01), math.log(0.4), 16)).tolist()
    table = {}
    for arm in ("temporal", "joint"):
        table[arm] = []
        for tau in taus:
            _, tok, _ = run(model, data, idx, dict(arm=arm, tau=tau), ne=ne, nm=nm)
            table[arm].append(dict(tau=tau, tokens=tok.mean().item()))
            print(arm, f"tau={tau:.4f} tokens={table[arm][-1]['tokens']:.1f}", flush=True)
    jdump(OUT / "calibration.json", table)


# ---------------------------------------------------------------- sweep
class Clip:
    def __init__(self):
        from transformers import CLIPModel, CLIPTokenizer
        name = "openai/clip-vit-large-patch14"
        self.m = CLIPModel.from_pretrained(name, torch_dtype=torch.float16).cuda().eval()
        self.tok = CLIPTokenizer.from_pretrained(name)
        self.mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device="cuda")[:, None, None]
        self.std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device="cuda")[:, None, None]

    @torch.no_grad()
    def score(self, img01, texts):
        x = F.interpolate(img01, size=224, mode="bicubic", antialias=True).clamp(0, 1)
        x = ((x - self.mean) / self.std).half()
        t = self.tok(texts, padding=True, truncation=True, max_length=77, return_tensors="pt").to("cuda")
        ie = F.normalize(self.m.visual_projection(self.m.vision_model(pixel_values=x).pooler_output).float(), dim=-1)
        te = F.normalize(self.m.text_projection(self.m.text_model(**t).pooler_output).float(), dim=-1)
        return (100 * (ie * te).sum(-1)).clamp_min(0).cpu()


def sweep(args):
    import lpips
    from diffusers import AutoencoderKL
    model, _ = load_model()
    data = eval_data()
    ne, nm = (t.cuda() for t in null_text())
    cal = json.loads((OUT / "calibration.json").read_text()) if (OUT / "calibration.json").exists() else None
    specs = arm_specs(cal)
    vae = AutoencoderKL.from_pretrained("PixArt-alpha/PixArt-XL-2-1024-MS", subfolder="vae", torch_dtype=torch.bfloat16).cuda().eval()
    lp = lpips.LPIPS(net="alex", verbose=False).cuda().eval()
    inc, clip = Inception(), Clip()
    idx = list(range(N_EVAL))
    ref_path = ART / "ref512_teacher20.pt"
    ref = torch.load(ref_path, weights_only=True) if ref_path.exists() else None
    arms = args.arms.split(",") if args.arms else list(specs)
    if ref is None and "teacher20" in arms:
        arms = ["teacher20"] + [a for a in arms if a != "teacher20"]
    for name in arms:
        out_path = ART / f"metrics/{name}.pt"
        if out_path.exists():
            print("skip", name, flush=True)
            continue
        if ref is None and name != "teacher20":
            raise RuntimeError("teacher20 must be evaluated first (reference images)")
        spec = specs[name]
        t0 = time.time()
        lat, tok, turn = run(model, data, idx, spec, ne=ne, nm=nm)
        t_sample = time.time() - t0
        lp_vals, clip_vals, feats, imgs512 = [], [], [], []
        with torch.no_grad():
            for i in range(0, N_EVAL, 8):
                z = lat[i:i + 8].cuda()
                im = vae.decode(z / vae.config.scaling_factor).sample.float().clamp(-1, 1)
                im512 = F.interpolate(im, size=512, mode="bilinear", antialias=True)
                im01 = (im512 + 1) / 2
                feats.append(inc(im01))
                clip_vals.append(clip.score((im + 1) / 2, data["prompts"][i:i + 8]))
                if name == "teacher20" and ref is None:
                    imgs512.append(im512.half().cpu())
                else:
                    lp_vals.append(lp(im512, ref[i:i + 8].cuda().float()).flatten().cpu())
                if i == 0:
                    from torchvision.utils import save_image
                    (ART / "samples").mkdir(parents=True, exist_ok=True)
                    save_image(im01[:8], ART / f"samples/{name}.jpg", nrow=8)
        if name == "teacher20" and ref is None:
            ref = torch.cat(imgs512)
            torch.save(ref, ref_path)
            lp_vals = [torch.zeros(N_EVAL)]
        res = dict(name=name, spec=spec, tokens=tok, turnover=turn, lpips=torch.cat(lp_vals), clip=torch.cat(clip_vals),
                   feats=torch.cat(feats), sample_seconds=t_sample)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(res, out_path)
        torch.save(lat.half(), ART / f"lat_{name}.pt")
        print(f"{name}: tokens={tok.mean():.0f} lpips={res['lpips'].mean():.4f} clip={res['clip'].mean():.2f} "
              f"({t_sample:.0f}s sampling)", flush=True)


# ---------------------------------------------------------------- flops / latency
def flops(args):
    from torch.utils.flop_counter import FlopCounterMode
    model, _ = load_model()
    B = 2  # one image, CFG
    x = torch.randn(B, 4, 128, 128, device="cuda", dtype=torch.bfloat16)
    t = torch.full((B,), 500, device="cuda")
    e = torch.randn(B, 120, 4096, device="cuda", dtype=torch.bfloat16)
    m = torch.ones(B, 120, device="cuda")
    res = {}
    with torch.no_grad():
        with FlopCounterMode(display=False) as fc:
            model.teacher(x, t, e, m)
        res["teacher"] = fc.get_total_flops()
        for k4 in range(0, 257, 32):  # k4 blocks at p=4, rest fine
            lay = torch.full((B, NB, NB), 2, device="cuda")
            lay.view(B, -1)[:, :k4] = 4
            with FlopCounterMode(display=False) as fc:
                model(x, t, e, m, lay, force=True)
            res[str(4096 - 12 * k4)] = fc.get_total_flops()
        for k8 in range(32, 257, 32):  # all p4 except k8 blocks at p8
            lay = torch.full((B, NB, NB), 4, device="cuda")
            lay.view(B, -1)[:, :k8] = 8
            with FlopCounterMode(display=False) as fc:
                model(x, t, e, m, lay)
            res[str(1024 - 3 * k8)] = fc.get_total_flops()
    jdump(OUT / "flops.json", res)
    print(res, flush=True)


def latency(args):
    model, _ = load_model()
    data = eval_data()
    ne, nm = (t.cuda() for t in null_text())
    cal = json.loads((OUT / "calibration.json").read_text())
    specs = arm_specs(cal)
    arms = args.arms.split(",") if args.arms else [a for a in specs if "random" not in a]
    rows = []
    for name in arms:
        spec = specs[name]
        kw = {k: v for k, v in spec.items() if k not in ("arm", "batch")}
        fn = lambda: sample(model, [data["seeds"][0]], data["embeds"][:1].cuda(), data["masks"][:1].cuda(),  # noqa: E731
                            ne, nm, arm=spec["arm"], **kw)
        fn()
        ts = []
        for _ in range(5):
            torch.cuda.synchronize()
            s = time.time()
            fn()
            torch.cuda.synchronize()
            ts.append(time.time() - s)
        rows.append(dict(name=name, median_s=float(np.median(ts))))
        print(rows[-1], flush=True)
    jdump(OUT / "latency.json", rows)


# ---------------------------------------------------------------- report
def step_flops(table, n):
    pts = sorted((int(k), v) for k, v in table.items() if k != "teacher")
    xs, ys = np.array([p[0] for p in pts], float), np.array([p[1] for p in pts], float)
    return float(np.polyval(np.polyfit(xs, ys, 2), n))


def report(args):
    fl = json.loads((OUT / "flops.json").read_text())
    lat = {r["name"]: r["median_s"] for r in json.loads((OUT / "latency.json").read_text())} if (OUT / "latency.json").exists() else {}
    R = {p.stem: torch.load(p, weights_only=False) for p in sorted((ART / "metrics").glob("*.pt"))}
    ref = R["teacher20"]
    ref_stats = stats_of(ref["feats"])
    rows = {}
    for name, r in R.items():
        tok = r["tokens"]  # images x steps
        steps = tok.shape[1]
        per_step = []
        for s in range(steps):
            n = tok[:, s]
            per_step.append(torch.where(n >= 4096, torch.full_like(n, fl["teacher"]),
                                        torch.tensor([step_flops(fl, v) for v in n.tolist()])))
        gflops = torch.stack(per_step, 1).sum(1).mean().item() / 1e9
        rows[name] = dict(tokens=tok.mean().item(), steps=steps, gflops=gflops,
                          fid_t=fid(stats_of(r["feats"]), ref_stats) if name != "teacher20" else 0.0,
                          lpips=r["lpips"].mean().item(), lpips_ci=boot_ci(r["lpips"].numpy()) if name != "teacher20" else None,
                          clip=r["clip"].mean().item(), turnover=float(np.mean(r["turnover"])) if r["turnover"] else 0.0,
                          latency_s=lat.get(name), tau=r["spec"].get("tau"))
    tl = lat.get("teacher20")

    def contrast(a, b):
        d = (R[a]["lpips"] - R[b]["lpips"]).numpy()
        return float(d.mean()), boot_ci(d)

    def beats(a, b):
        if a not in R or b not in R:
            return None
        m, ci = contrast(a, b)
        ok = (ci[1] < 0, rows[a]["fid_t"] < rows[b]["fid_t"], rows[a]["tokens"] <= rows[b]["tokens"] + 32)
        return dict(delta=m, ci=ci, fid=(rows[a]["fid_t"], rows[b]["fid_t"]), tokens=(rows[a]["tokens"], rows[b]["tokens"]),
                    checks=ok, beats=all(ok))

    dec = {}
    for T in BUDGETS:
        dec[f"joint_vs_temporal_T{T}"] = beats(f"joint_T{T}", f"temporal_T{T}")
        dec[f"joint_vs_joint_random_T{T}"] = beats(f"joint_T{T}", f"joint_random_T{T}")
        dec[f"spatial_vs_spatial_random_T{T}"] = beats(f"spatial_T{T}", f"spatial_random_T{T}")
    wins = sum(bool(dec[f"joint_vs_temporal_T{T}"] and dec[f"joint_vs_temporal_T{T}"]["beats"]) for T in BUDGETS)
    teachers = [n for n in rows if n.startswith("teacher") and n != "teacher20_b8"]
    dominated = {}
    for n, r in rows.items():
        if n.startswith("teacher") or n == "fine_token":
            continue
        by_lat = [k for k in teachers if r["latency_s"] is not None and rows[k]["latency_s"] is not None
                  and rows[k]["latency_s"] <= r["latency_s"] and rows[k]["lpips"] <= r["lpips"]]
        by_fl = [k for k in teachers if rows[k]["gflops"] <= r["gflops"] and rows[k]["lpips"] <= r["lpips"]]
        dominated[n] = dict(by_latency=by_lat, by_gflops=by_fl)
    jdump(OUT / "stage2_results.json", dict(rows=rows, decisions=dec, h1_wins=wins, dominated=dominated))
    L = ["# Stage 2: mixed-patch PixArt-α 1024 — matched evaluation", "",
         f"{N_EVAL} held-out COCO val2017 captions; reference = 20-step teacher regenerated in this run. LPIPS at 512 px "
         "(95% bootstrap CI); FID-1K vs teacher images; CLIP ViT-L/14 score; executed GFLOPs (both CFG branches); "
         "batch-1 bf16 latency (20-step loop incl. selector, excl. text encoder/VAE). Pre-registration: "
         "`preregistration_stage2.md`.", "",
         "| Arm | τ | Tokens/step | GFLOPs/img | FID-T | LPIPS [95% CI] | CLIP | Turnover | Latency (s) | Speedup |",
         "|---|---:|---:|---:|---:|---|---:|---:|---:|---:|"]
    for n, r in sorted(rows.items(), key=lambda kv: -kv[1]["gflops"]):
        ci = f"[{r['lpips_ci'][0]:.4f}, {r['lpips_ci'][1]:.4f}]" if r["lpips_ci"] else ""
        sp = f"{tl / r['latency_s']:.2f}×" if tl and r["latency_s"] else "—"
        la = f"{r['latency_s']:.3f}" if r["latency_s"] else "—"
        tau = f"{r['tau']:.4f}" if r["tau"] else "—"
        L.append(f"| {n} | {tau} | {r['tokens']:.0f} | {r['gflops']:.0f} | {r['fid_t']:.2f} | {r['lpips']:.4f} {ci} | "
                 f"{r['clip']:.2f} | {r['turnover']:.3f} | {la} | {sp} |")
    L += ["", "## Pre-registered decisions", "",
          "| Contrast | Tokens (a / b) | FID-T (a / b) | ΔLPIPS [95% CI] | (i) | (ii) | (iii) | beats |", "|---|---|---|---|:-:|:-:|:-:|:-:|"]
    for k, d in dec.items():
        if d is None:
            L.append(f"| {k} | missing | | | | | | |")
            continue
        c = ["✓" if v else "✗" for v in d["checks"]]
        L.append(f"| {k} | {d['tokens'][0]:.0f} / {d['tokens'][1]:.0f} | {d['fid'][0]:.2f} / {d['fid'][1]:.2f} | "
                 f"{d['delta']:+.4f} [{d['ci'][0]:+.4f}, {d['ci'][1]:+.4f}] | {c[0]} | {c[1]} | {c[2]} | {'✓' if d['beats'] else '✗'} |")
    L += ["", f"**H1 at 1024 px** (joint beats temporal at ≥ 2 of 3 budgets): {wins}/3 → "
          f"**{'SUPPORTED' if wins >= 2 else 'NOT SUPPORTED'}**", "", "## Fewer-steps dominance", "",
          "| Adapted arm | dominated by (latency & LPIPS) | dominated by (GFLOPs & LPIPS) |", "|---|---|---|"]
    for n, d in dominated.items():
        L.append(f"| {n} | {', '.join(d['by_latency']) or 'none'} | {', '.join(d['by_gflops']) or 'none'} |")
    (OUT / "stage2_report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["calibrate", "sweep", "flops", "latency", "report"])
    p.add_argument("--arms", default="")
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    dict(calibrate=calibrate, sweep=sweep, flops=flops, latency=latency, report=report)[args.cmd](args)


if __name__ == "__main__":
    main()
