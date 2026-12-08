import torch, lpips
from diffusers import PixArtAlphaPipeline, AutoencoderKL
from apt_dit.mixed_pixart import MixedPatchPixArt, null_text
from apt_dit.mixed_pixart_sample import sample
sh = torch.load("artifacts/pixart_data/train/shard_0000.pt", map_location="cpu", weights_only=False)
pipe = PixArtAlphaPipeline.from_pretrained("PixArt-alpha/PixArt-XL-2-1024-MS", text_encoder=None, torch_dtype=torch.bfloat16).to("cuda")
ne, nm = null_text()
m = MixedPatchPixArt(pipe.transformer, rank=32).cuda().to(torch.bfloat16).eval()
idx = list(range(8)); seeds = [sh["seeds"][i] for i in idx]
args = (sh["embeds"][idx].cuda(), sh["masks"][idx].cuda(), ne.cuda(), nm.cuda())
a, _ = sample(m, seeds, *args); b, _ = sample(m, seeds, *args)
rel = lambda u, v: ((u.float() - v.float()).norm() / v.float().norm()).item()
print("same-process rerun rel:", rel(a, b))
vae = pipe.vae; lp = lpips.LPIPS(net="alex").cuda()
@torch.no_grad()
def dec(z):
    im = vae.decode(z.to(torch.bfloat16) / vae.config.scaling_factor).sample.float().clamp(-1, 1)
    return torch.nn.functional.interpolate(im, size=512, mode="bilinear", antialias=True)
ia, ist = dec(a), dec(sh["latents"][idx].cuda())
print("LPIPS mine vs stored (512px):", lp(ia, ist).flatten().tolist())
c, _ = sample(m, seeds, *args, steps=10)
print("LPIPS teacher-10 vs teacher-20 (mine):", lp(dec(c), ia).flatten().mean().item())
