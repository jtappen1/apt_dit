import torch
from diffusers import PixArtAlphaPipeline
from apt_dit.mixed_pixart import MixedPatchPixArt, null_text
from apt_dit.mixed_pixart_sample import sample
sh = torch.load("artifacts/pixart_data/train/shard_0000.pt", map_location="cpu", weights_only=False)
pipe = PixArtAlphaPipeline.from_pretrained("PixArt-alpha/PixArt-XL-2-1024-MS", text_encoder=None, torch_dtype=torch.bfloat16).to("cuda")
ne, nm = null_text()
def run_pipe(idx):
    B = len(idx)
    gens = [torch.Generator("cuda").manual_seed(sh["seeds"][i]) for i in idx]
    return pipe(prompt=None, negative_prompt=None, prompt_embeds=sh["embeds"][idx].cuda(), prompt_attention_mask=sh["masks"][idx].cuda(),
                negative_prompt_embeds=ne.cuda().expand(B, -1, -1), negative_prompt_attention_mask=nm.cuda().expand(B, -1),
                num_inference_steps=20, guidance_scale=4.5, generator=gens, output_type="latent", height=1024, width=1024,
                use_resolution_binning=False).images.float()
ref = sh["latents"][:16].cuda().float()
rel = lambda a, b: ((a - b).norm() / b.norm()).item()
p16 = run_pipe(list(range(16)))
print("pipeline batch16 rerun vs stored:", rel(p16, ref))
p4 = run_pipe(list(range(4)))
print("pipeline batch4 vs stored:", rel(p4, ref[:4]))
m = MixedPatchPixArt(pipe.transformer, rank=32).cuda().to(torch.bfloat16).eval()
x, _ = sample(m, [sh["seeds"][i] for i in range(4)], sh["embeds"][:4].cuda(), sh["masks"][:4].cuda(), ne.cuda(), nm.cuda())
print("mine batch4 vs pipeline batch4:", rel(x.float(), p4))
print("per-image rel (pipe b4 vs stored):", [round(rel(p4[i], ref[i]), 4) for i in range(4)])
