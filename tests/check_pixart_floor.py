import torch
from apt_dit.mixed_pixart import MixedPatchPixArt, load_teacher, null_text
from apt_dit.mixed_pixart_sample import sample
sh = torch.load("artifacts/pixart_data/train/shard_0002.pt", map_location="cpu", weights_only=False)
m = MixedPatchPixArt(load_teacher(), rank=32, grad_ckpt=False).cuda().to(torch.bfloat16).eval()
B = 4; x = sh["latents"][:B].cuda().to(torch.bfloat16); x = x + torch.randn_like(x)
e = sh["embeds"][:B].cuda(); mk = sh["masks"][:B].cuda()
for t in (999, 500, 50):
    tt = torch.full((B,), t, device="cuda")
    with torch.no_grad():
        a = m.teacher(x, tt, e, mk); b = m(x, tt, e, mk, torch.full((B, 16, 16), 2, device="cuda"), force=True)
    print(f"t={t}: forced token path vs teacher max abs diff {(a.float()-b.float()).abs().max().item():.3e}")
ne, nm = (v.cuda() for v in null_text())
seeds = sh["seeds"][:8]; args = (sh["embeds"][:8].cuda(), sh["masks"][:8].cuda(), ne, nm)
r, _ = sample(m, seeds, *args); f, _ = sample(m, seeds, *args, arm="fine_token")
print("20-step latents fine_token vs teacher rel:", ((f.float()-r.float()).norm()/r.float().norm()).item())
