import torch
from apt_dit.mixed_pixart import MixedPatchPixArt, load_teacher, null_text
from apt_dit.mixed_pixart_sample import sample
sh = torch.load("artifacts/pixart_data/train/shard_0000.pt", map_location="cpu", weights_only=False)
ne, nm = null_text(); print("null mask tokens:", int(nm.sum()))
m = MixedPatchPixArt(load_teacher(), rank=32).cuda().to(torch.bfloat16).eval()
idx = list(range(4))
x, st = sample(m, [sh["seeds"][i] for i in idx], sh["embeds"][idx].cuda(), sh["masks"][idx].cuda(), ne.cuda(), nm.cuda())
ref = sh["latents"][idx].cuda().float()
print("teacher-arm vs pipeline latents: max abs", (x.float() - ref).abs().max().item(), "rel", ((x.float()-ref).norm()/ref.norm()).item())
for arm, kw in (("uniform4", {}), ("joint", dict(tau=3e-3)), ("spatial", dict(target=2400))):
    y, st = sample(m, [sh["seeds"][i] for i in idx], sh["embeds"][idx].cuda(), sh["masks"][idx].cuda(), ne.cuda(), nm.cuda(), arm=arm, **kw)
    print(arm, "mean tokens", st["tokens"].mean().item(), "finite", bool(torch.isfinite(y.float()).all()))
