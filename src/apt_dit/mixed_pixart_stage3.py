"""Stage 3 (see results/pixart/preregistration_stage3.md): token-matched H1 re-test and multi-batch throughput.

  match        fresh prompts 1000-1999: teacher-k arms, temporal at Stage 2 tau, jointM / joint_randomM with tau searched
               on TOKEN COUNTS ONLY to match temporal's mean tokens (+-16); quality computed only on the accepted run
  throughput   per-image sampling time at batch 1/8/16 for all arms of a stage (--stage 2|3), otherwise-idle GPU
  report       stage3_report.md / stage3_results.json with the pre-registered decisions
"""
import argparse
import json
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from .mixed_eval import Inception, boot_ci, fid, stats_of, tau_for
from .mixed_pixart import null_text
from .mixed_pixart_eval import ART, BUDGETS, OUT, Clip, arm_specs, eval_data, jdump, load_model, run, step_flops
from .mixed_pixart_sample import sample

S3 = ART / "stage3"
IDX3 = list(range(1000, 2000))
TOL = 16
MAX_RUNS = 8
TEACHERS = (20, 14, 10, 7, 5)
ARMS = ("joint", "joint_random")       # matched arms (Stage 4: ("gated",))
EXTRA = {}                             # extra sampler kwargs for matched arms (Stage 4: gate=10)
TAG = "Stage 3"


class Evaluator:
    def __init__(self, data, idx):
        import lpips
        from diffusers import AutoencoderKL
        self.data, self.idx = data, idx
        self.vae = AutoencoderKL.from_pretrained("PixArt-alpha/PixArt-XL-2-1024-MS", subfolder="vae",
                                                 torch_dtype=torch.bfloat16).cuda().eval()
        self.lp = lpips.LPIPS(net="alex", verbose=False).cuda().eval()
        self.inc, self.clip = Inception(), Clip()

    @torch.no_grad()
    def __call__(self, name, lat, ref):
        lp_vals, clip_vals, feats, imgs = [], [], [], []
        prompts = [self.data["prompts"][j] for j in self.idx]
        for i in range(0, len(lat), 8):
            im = self.vae.decode(lat[i:i + 8].cuda() / self.vae.config.scaling_factor).sample.float().clamp(-1, 1)
            im512 = F.interpolate(im, size=512, mode="bilinear", antialias=True)
            im01 = (im512 + 1) / 2
            feats.append(self.inc(im01))
            clip_vals.append(self.clip.score((im + 1) / 2, prompts[i:i + 8]))
            if ref is None:
                imgs.append(im512.half().cpu())
            else:
                lp_vals.append(self.lp(im512, ref[i:i + 8].cuda().float()).flatten().cpu())
            if i == 0:
                from torchvision.utils import save_image
                (S3 / "samples").mkdir(parents=True, exist_ok=True)
                save_image(im01[:8], S3 / f"samples/{name}.jpg", nrow=8)
        out = dict(clip=torch.cat(clip_vals), feats=torch.cat(feats),
                   lpips=torch.cat(lp_vals) if lp_vals else torch.zeros(len(lat)))
        return out, (torch.cat(imgs) if imgs else None)


def match(args):
    model, _ = load_model()
    data = eval_data()
    ne, nm = (t.cuda() for t in null_text())
    cal = json.loads((OUT / "calibration.json").read_text())
    specs2 = arm_specs(cal)
    cal_learned = None
    if any(a.endswith("_learned") for a in ARMS):
        from . import mixed_pixart_sample as smp
        from .mixed_pixart_selector import LearnedScores
        smp.SELECTOR = LearnedScores()
        cal_learned = json.loads((OUT / "calibration_learned.json").read_text())
    ev = Evaluator(data, IDX3)
    (S3 / "metrics").mkdir(parents=True, exist_ok=True)
    ref_path = S3 / "ref512_teacher20.pt"
    ref = torch.load(ref_path, weights_only=True) if ref_path.exists() else None

    def finish(name, spec, lat, tok, turn, secs, extra=None):
        nonlocal ref
        res, imgs = ev(name, lat, ref)
        if ref is None:
            assert name == "teacher20"
            ref = imgs
            torch.save(ref, ref_path)
        res.update(name=name, spec=spec, tokens=tok, turnover=turn, sample_seconds=secs, **(extra or {}))
        torch.save(res, S3 / f"metrics/{name}.pt")
        torch.save(lat.half(), S3 / f"lat_{name}.pt")
        print(f"{name}: tokens={tok.float().mean():.1f} lpips={res['lpips'].mean():.4f} clip={res['clip'].mean():.2f} "
              f"({secs:.0f}s sampling)", flush=True)
        return res

    def plain(name, spec):
        p = S3 / f"metrics/{name}.pt"
        if p.exists():
            print("skip", name, flush=True)
            return torch.load(p, weights_only=False)
        t0 = time.time()
        lat, tok, turn = run(model, data, IDX3, spec, ne=ne, nm=nm)
        return finish(name, spec, lat, tok, turn, time.time() - t0)

    for k in TEACHERS:  # teacher20 first: reference images
        plain(f"teacher{k}", dict(arm="fine", steps=k))
    for T in BUDGETS:
        target = plain(f"temporal_T{T}", specs2[f"temporal_T{T}"])["tokens"].float().mean().item()
        for a in ARMS:
            name = f"{a}M_T{T}"
            if (S3 / f"metrics/{name}.pt").exists():
                print("skip", name, flush=True)
                continue
            # --- tau search on token counts only (no decoding, no quality metric) ---
            hist, best = [], None
            lo = hi = None  # lo: (log tau, tokens > target); hi: (log tau, tokens < target)
            lt = math.log(tau_for(cal_learned[a] if a.endswith("_learned") else cal["joint"], target))
            nstep = 0
            for it in range(MAX_RUNS):
                t0 = time.time()
                lat, tok, turn = run(model, data, IDX3, dict(arm=a, tau=math.exp(lt), **EXTRA.get(a, {})), ne=ne, nm=nm)
                secs = time.time() - t0
                m = tok.float().mean().item()
                hist.append(dict(tau=math.exp(lt), tokens=m, seconds=secs))
                print(f"  search {name} it={it} tau={math.exp(lt):.5f} tokens={m:.1f} target={target:.1f}", flush=True)
                if best is None or abs(m - target) < abs(best[1] - target):
                    best = (lt, m, lat, tok, turn, secs)
                if abs(m - target) <= TOL:
                    break
                if m > target:
                    lo = (lt, m) if lo is None or lt > lo[0] else lo
                else:
                    hi = (lt, m) if hi is None or lt < hi[0] else hi
                if lo is not None and hi is not None:
                    w = (lo[1] - target) / (lo[1] - hi[1])
                    lt = lo[0] + w * (hi[0] - lo[0])
                else:  # not bracketed yet: step outward, doubling the step each time
                    nstep += 1
                    lt = lt + (1 if m > target else -1) * math.log(1.06) * 2 ** (nstep - 1)
                del lat, tok
            lt, m, lat, tok, turn, secs = best
            finish(name, dict(arm=a, tau=math.exp(lt), **EXTRA.get(a, {})), lat, tok, turn, secs,
                   extra=dict(search=hist, target_tokens=target, matched=abs(m - target) <= TOL))
            del lat, tok, best


def stage_arms(stage):
    if stage == 2:
        specs = arm_specs(json.loads((OUT / "calibration.json").read_text()))
        specs.pop("teacher20_b8")
        return specs, 0
    specs = {p.stem: torch.load(p, weights_only=False)["spec"] for p in sorted((S3 / "metrics").glob("*.pt"))}
    return specs, IDX3[0]


def throughput(args):
    model, _ = load_model()
    data = eval_data()
    ne, nm = (t.cuda() for t in null_text())
    specs, i0 = stage_arms(args.stage)
    names = args.arms.split(",") if args.arms else list(specs)
    path = OUT / f"throughput_stage{args.stage}.json"
    rows = json.loads(path.read_text()) if path.exists() else {}
    for name in names:
        spec = specs[name]
        kw = {k: v for k, v in spec.items() if k not in ("arm", "batch")}
        rows.setdefault(name, {})
        for b, n in ((1, 16), (8, 32), (16, 64)):
            if str(b) in rows[name]:
                continue

            def go(j0, bb, rs):
                ix = list(range(j0, j0 + bb))
                return sample(model, [data["seeds"][j] for j in ix], data["embeds"][ix].cuda(), data["masks"][ix].cuda(),
                              ne, nm, arm=spec["arm"], random_seed=rs, **kw)[1]["tokens"]
            go(i0 + 64, b, 999)  # warm-up on prompts outside the timed set
            torch.cuda.synchronize()
            t0, toks = time.time(), []
            for j in range(0, n, b):
                toks.append(go(i0 + j, b, j))
            torch.cuda.synchronize()
            secs = time.time() - t0
            rows[name][str(b)] = dict(per_image_s=secs / n, images=n, tokens=torch.cat(toks).float().mean().item())
            print(name, b, rows[name][str(b)], flush=True)
            jdump(path, rows)


def rows_of(mdir):
    fl = json.loads((OUT / "flops.json").read_text())
    R = {p.stem: torch.load(p, weights_only=False) for p in sorted(mdir.glob("*.pt"))}
    ref_stats = stats_of(R["teacher20"]["feats"])
    rows = {}
    for name, r in R.items():
        tok = r["tokens"]
        per_step = [torch.where(tok[:, s] >= 4096, torch.full_like(tok[:, s], fl["teacher"]),
                                torch.tensor([step_flops(fl, v) for v in tok[:, s].tolist()])) for s in range(tok.shape[1])]
        rows[name] = dict(tokens=tok.float().mean().item(), gflops=torch.stack(per_step, 1).sum(1).float().mean().item() / 1e9,
                          fid_t=fid(stats_of(r["feats"]), ref_stats) if name != "teacher20" else 0.0,
                          lpips=r["lpips"].mean().item(),
                          lpips_ci=boot_ci(r["lpips"].numpy()) if name != "teacher20" else None,
                          clip=r["clip"].mean().item(), tau=r["spec"].get("tau"),
                          matched=r.get("matched"), target_tokens=r.get("target_tokens"),
                          search_runs=len(r["search"]) if "search" in r else None)
    return R, rows


def beats(R, rows, a, b):
    d = (R[a]["lpips"] - R[b]["lpips"]).numpy()
    ci = boot_ci(d)
    ok = (ci[1] < 0, rows[a]["fid_t"] < rows[b]["fid_t"], rows[a]["tokens"] <= rows[b]["tokens"] + 32)
    return dict(delta=float(d.mean()), ci=ci, fid=(rows[a]["fid_t"], rows[b]["fid_t"]),
                tokens=(rows[a]["tokens"], rows[b]["tokens"]), checks=ok, beats=all(ok))


def dominance(rows, thr):
    teachers = [n for n in rows if n.startswith("teacher") and n != "teacher20_b8"]
    out = {}
    for n, r in rows.items():
        if n.startswith("teacher") or n == "fine_token":
            continue
        out[n] = {}
        for b in ("1", "8", "16"):
            if n not in thr or b not in thr[n]:
                out[n][b] = None
                continue
            t = thr[n][b]["per_image_s"]
            out[n][b] = [k for k in teachers if k in thr and b in thr[k] and thr[k][b]["per_image_s"] <= t
                         and rows[k]["lpips"] <= r["lpips"]]
    return out


def report(args):
    R, rows = rows_of(S3 / "metrics")
    dec = {}
    for T in BUDGETS:
        dec[f"jointM_vs_temporal_T{T}"] = beats(R, rows, f"jointM_T{T}", f"temporal_T{T}")
        dec[f"jointM_vs_joint_randomM_T{T}"] = beats(R, rows, f"jointM_T{T}", f"joint_randomM_T{T}")
    wins = sum(dec[f"jointM_vs_temporal_T{T}"]["beats"] for T in BUDGETS)
    thr = {s: json.loads((OUT / f"throughput_stage{s}.json").read_text()) for s in (2, 3)
           if (OUT / f"throughput_stage{s}.json").exists()}
    _, rows2 = rows_of(ART / "metrics")
    dom = {3: dominance(rows, thr.get(3, {})), 2: dominance(rows2, thr.get(2, {}))}
    jdump(OUT / "stage3_results.json", dict(rows=rows, decisions=dec, h1_prime_wins=wins, throughput=thr,
                                            dominance={str(k): v for k, v in dom.items()}))
    L = ["# Stage 3: token-matched H1 re-test and throughput (PixArt-α 1024)", "",
         "Pre-registration: `preregistration_stage3.md`. Fresh prompts (eval split 1,000-1,999); same frozen adapter, sampler "
         "and metrics as Stage 2. jointM / joint_randomM τ chosen on token counts only to match temporal (±16).", "",
         "## Part A: matched arms", "",
         "| Arm | τ | Tokens/step | target | search runs | GFLOPs/img | FID-T | LPIPS [95% CI] | CLIP |",
         "|---|---:|---:|---:|---:|---:|---:|---|---:|"]
    for n, r in sorted(rows.items(), key=lambda kv: -kv[1]["gflops"]):
        ci = f"[{r['lpips_ci'][0]:.4f}, {r['lpips_ci'][1]:.4f}]" if r["lpips_ci"] else ""
        L.append(f"| {n} | {r['tau']:.4f} | {r['tokens']:.1f} | {r['target_tokens']:.1f} | {r['search_runs']} | "
                 if r["tau"] and r["target_tokens"] else f"| {n} | {r['tau']:.4f} | {r['tokens']:.1f} | — | — | "
                 if r["tau"] else f"| {n} | — | {r['tokens']:.1f} | — | — | ")
        L[-1] += f"{r['gflops']:.0f} | {r['fid_t']:.2f} | {r['lpips']:.4f} {ci} | {r['clip']:.2f} |"
    L += ["", "## Pre-registered decisions", "",
          "| Contrast | Tokens (a / b) | FID-T (a / b) | ΔLPIPS [95% CI] | (i) | (ii) | (iii) | beats |",
          "|---|---|---|---|:-:|:-:|:-:|:-:|"]
    for k, d in dec.items():
        c = ["✓" if v else "✗" for v in d["checks"]]
        L.append(f"| {k} | {d['tokens'][0]:.1f} / {d['tokens'][1]:.1f} | {d['fid'][0]:.2f} / {d['fid'][1]:.2f} | "
                 f"{d['delta']:+.4f} [{d['ci'][0]:+.4f}, {d['ci'][1]:+.4f}] | {c[0]} | {c[1]} | {c[2]} | {'✓' if d['beats'] else '✗'} |")
    L += ["", f"**H1′ (token-matched)**: jointM beats temporal at {wins}/3 budgets → "
          f"**{'SUPPORTED' if wins >= 2 else 'NOT SUPPORTED'}**", "", "## Part B: per-image sampling time (s) by batch size", ""]
    for s in (2, 3):
        if s not in thr:
            L.append(f"(stage {s} throughput missing)")
            continue
        rr = rows2 if s == 2 else rows
        L += [f"### Stage {s} arms", "", "| Arm | LPIPS | b=1 | b=8 | b=16 | dominated at b=1 | b=8 | b=16 |",
              "|---|---:|---:|---:|---:|---|---|---|"]
        for n in sorted(thr[s], key=lambda n: -rr[n]["gflops"] if n in rr else 0):
            t = thr[s][n]
            cells = [f"{t[b]['per_image_s']:.3f}" if b in t else "—" for b in ("1", "8", "16")]
            dm = dom[s].get(n)
            dcells = ["—"] * 3 if dm is None else [", ".join(dm[b]) or "**none**" if dm[b] is not None else "—" for b in ("1", "8", "16")]
            L.append(f"| {n} | {rr[n]['lpips']:.4f} | " + " | ".join(cells) + " | " + " | ".join(dcells) + " |")
        L.append("")
    (OUT / "stage3_report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


def report4(args):
    R, rows = rows_of(S3 / "metrics")
    dec = {f"gatedM_vs_temporal_T{T}": beats(R, rows, f"gatedM_T{T}", f"temporal_T{T}") for T in BUDGETS}
    wins = sum(d["beats"] for d in dec.values())
    jdump(OUT / "stage4_results.json", dict(rows=rows, decisions=dec, h1_wins=wins, gate=EXTRA["gated"]["gate"]))
    L = ["# Stage 4: step-gated joint vs temporal, token-matched (PixArt-α 1024)", "",
         "Pre-registration: `preregistration_stage4.md`. Fresh prompts (eval split 2,000-2,999); same frozen adapter, sampler "
         f"and metrics as Stages 2-3. gated = temporal rule at steps 3-{EXTRA['gated']['gate'] - 1}, joint rule from step "
         f"{EXTRA['gated']['gate']}; one τ chosen on token counts only to match temporal (±16).", "",
         "| Arm | τ | Tokens/step | target | search runs | GFLOPs/img | FID-T | LPIPS [95% CI] | CLIP |",
         "|---|---:|---:|---:|---:|---:|---:|---|---:|"]
    for n, r in sorted(rows.items(), key=lambda kv: -kv[1]["gflops"]):
        ci = f"[{r['lpips_ci'][0]:.4f}, {r['lpips_ci'][1]:.4f}]" if r["lpips_ci"] else ""
        tau = f"{r['tau']:.4f}" if r["tau"] else "—"
        tgt = f"{r['target_tokens']:.1f}" if r["target_tokens"] else "—"
        L.append(f"| {n} | {tau} | {r['tokens']:.1f} | {tgt} | {r['search_runs'] or '—'} | {r['gflops']:.0f} | "
                 f"{r['fid_t']:.2f} | {r['lpips']:.4f} {ci} | {r['clip']:.2f} |")
    L += ["", "## Pre-registered decisions", "",
          "| Contrast | Tokens (a / b) | FID-T (a / b) | ΔLPIPS [95% CI] | (i) | (ii) | (iii) | beats |",
          "|---|---|---|---|:-:|:-:|:-:|:-:|"]
    for k, d in dec.items():
        c = ["✓" if v else "✗" for v in d["checks"]]
        L.append(f"| {k} | {d['tokens'][0]:.1f} / {d['tokens'][1]:.1f} | {d['fid'][0]:.2f} / {d['fid'][1]:.2f} | "
                 f"{d['delta']:+.4f} [{d['ci'][0]:+.4f}, {d['ci'][1]:+.4f}] | {c[0]} | {c[1]} | {c[2]} | {'✓' if d['beats'] else '✗'} |")
    L += ["", f"**H1″ (step-gated, token-matched)**: gated beats temporal at {wins}/3 budgets → "
          f"**{'SUPPORTED' if wins >= 2 else 'NOT SUPPORTED'}**"]
    (OUT / "stage4_report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


def report5(args):
    R, rows = rows_of(S3 / "metrics")
    pairs = {"primary": ("gated_learnedM", "temporal_learnedM"), "secondary": ("gated_learnedM", "temporal"),
             "replication_stage4": ("gatedM", "temporal")}
    dec = {k: {T: beats(R, rows, f"{a}_T{T}", f"{b}_T{T}") for T in BUDGETS} for k, (a, b) in pairs.items()}
    wins = {k: sum(d[T]["beats"] for T in BUDGETS) for k, d in dec.items()}
    jdump(OUT / "stage5_results.json", dict(rows=rows, decisions={k: {str(T): v for T, v in d.items()} for k, d in dec.items()},
                                            wins=wins))
    L = ["# Stage 5: learned selector + Stage 4 replication, token-matched (PixArt-α 1024)", "",
         "Pre-registration: `preregistration_stage5.md`. Fresh prompts (eval split 3,000-3,999); same frozen adapter, sampler "
         "and metrics as Stages 2-4. All adaptive arms' τ chosen on token counts only to match temporal (±16).", "",
         "| Arm | τ | Tokens/step | target | search runs | GFLOPs/img | FID-T | LPIPS [95% CI] | CLIP |",
         "|---|---:|---:|---:|---:|---:|---:|---|---:|"]
    for n, r in sorted(rows.items(), key=lambda kv: -kv[1]["gflops"]):
        ci = f"[{r['lpips_ci'][0]:.4f}, {r['lpips_ci'][1]:.4f}]" if r["lpips_ci"] else ""
        tau = f"{r['tau']:.5f}" if r["tau"] else "—"
        tgt = f"{r['target_tokens']:.1f}" if r["target_tokens"] else "—"
        L.append(f"| {n} | {tau} | {r['tokens']:.1f} | {tgt} | {r['search_runs'] or '—'} | {r['gflops']:.0f} | "
                 f"{r['fid_t']:.2f} | {r['lpips']:.4f} {ci} | {r['clip']:.2f} |")
    names = {"primary": "H1‴ (primary): gated_learned vs temporal_learned",
             "secondary": "secondary: gated_learned vs temporal (Δ³)",
             "replication_stage4": "replication of Stage 4: gated (Δ³) vs temporal (Δ³)"}
    for k in pairs:
        L += ["", f"## {names[k]}", "", "| Budget | Tokens (a / b) | FID-T (a / b) | ΔLPIPS [95% CI] | (i) | (ii) | (iii) | beats |",
              "|---|---|---|---|:-:|:-:|:-:|:-:|"]
        for T in BUDGETS:
            d = dec[k][T]
            c = ["✓" if v else "✗" for v in d["checks"]]
            L.append(f"| {T} | {d['tokens'][0]:.1f} / {d['tokens'][1]:.1f} | {d['fid'][0]:.2f} / {d['fid'][1]:.2f} | "
                     f"{d['delta']:+.4f} [{d['ci'][0]:+.4f}, {d['ci'][1]:+.4f}] | {c[0]} | {c[1]} | {c[2]} | {'✓' if d['beats'] else '✗'} |")
        L.append(f"\n**{wins[k]}/3 budgets → {'SUPPORTED' if wins[k] >= 2 else 'NOT SUPPORTED'}**")
    (OUT / "stage5_report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["match", "throughput", "report"])
    p.add_argument("--stage4", action="store_true", help="step-gated joint on fresh prompts 2000-2999")
    p.add_argument("--stage5", action="store_true", help="learned selector + Stage 4 replication on prompts 3000-3999")
    p.add_argument("--stage", type=int, default=3)
    p.add_argument("--arms", default="")
    p.add_argument("--smoke", action="store_true", help="16 prompts, 2 search runs, separate output folder")
    args = p.parse_args()
    global S3, IDX3, MAX_RUNS, OUT, TEACHERS, ARMS, EXTRA
    if args.stage4:
        S3, IDX3, TEACHERS, ARMS, EXTRA = ART / "stage4", list(range(2000, 3000)), (20,), ("gated",), {"gated": dict(gate=10)}
    if args.stage5:
        S3, IDX3, TEACHERS = ART / "stage5", list(range(3000, 4000)), (20,)
        ARMS = ("gated", "temporal_learned", "gated_learned")
        EXTRA = {"gated": dict(gate=10), "gated_learned": dict(gate=10)}
    if args.smoke:
        S3, IDX3, MAX_RUNS = ART / ("stage5_smoke" if args.stage5 else "stage4_smoke" if args.stage4 else "stage3_smoke"), [IDX3[0] + i for i in range(16)], 2
        smoke_out = OUT / "smoke"
        smoke_out.mkdir(exist_ok=True)
        for f in ("calibration.json", "flops.json", "calibration_learned.json"):
            if not (OUT / f).exists():
                continue
            (smoke_out / f).write_text((OUT / f).read_text())
        OUT = smoke_out
    torch.backends.cuda.matmul.allow_tf32 = True
    rep = report5 if args.stage5 else report4 if args.stage4 else report
    dict(match=match, throughput=throughput, report=rep)[args.cmd](args)


if __name__ == "__main__":
    main()
