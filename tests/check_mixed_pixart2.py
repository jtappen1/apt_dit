import torch
from apt_dit.mixed_pixart import MixedPatchPixArt, load_teacher, alphas_cumprod
from diffusers import DPMSolverMultistepScheduler
sh = torch.load("artifacts/pixart_data/train/shard_0000.pt", map_location="cpu", weights_only=False)
print({k: (tuple(v.shape) if hasattr(v, "shape") else len(v)) for k, v in sh.items() if v is not None})
sched = DPMSolverMultistepScheduler.from_pretrained("PixArt-alpha/PixArt-XL-2-1024-MS", subfolder="scheduler")
sched.set_timesteps(20); ts = sched.timesteps; print("timesteps", ts.tolist())
for dt in (torch.float32,):
    base = load_teacher(dtype=dt); m = MixedPatchPixArt(base, rank=32, grad_ckpt=False).cuda()
    B = 4
    enc = sh["embeds"][:B].cuda().to(dt); mask = sh["masks"][:B].cuda()
    for si in (2, 9, 16):  # traj state index = latent after step si -> input of step si+1
        x = sh["traj"][:B, si].cuda().to(dt); t = torch.full((B,), int(ts[si + 1]), device="cuda")
        with torch.no_grad():
            ref = m.teacher(x, t, enc, mask).float()
            lay = torch.full((B, 16, 16), 2, device="cuda"); lay[0, 0, 0] = 4
            out = m(x, t, enc, mask, lay).float()
            r = [((out[i] - ref[i]).norm() / ref[i].norm()).item() for i in (1, 2, 3)]
            msg = f"[{dt}] t={int(t[0])}: all-fine-in-token-path rel err {max(r):.2e}"
            for p in (4, 8):
                o = m(x, t, enc, mask, torch.full((B, 16, 16), p, device="cuda")).float()
                mse = ((o[:, :4] - ref[:, :4]) ** 2).mean().item()
                ab = alphas_cumprod()[int(t[0])].item()
                skip = (((1 - ab) ** .5 * x.float() - ref[:, :4]) ** 2).mean().item()
                msg += f" | p{p} eps-MSE {mse:.3f} (skip-only {skip:.3f}, target var {ref[:, :4].var().item():.3f})"
            print(msg)
