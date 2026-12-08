"""Stage 1 data: frozen PixArt-alpha 1024 teacher samples from COCO captions (no external images).

Splits (disjoint caption sources):
  train: one caption per image from COCO captions_train2017 (first N unique images, fixed shuffle)
  eval : one caption per image from COCO captions_val2017 (held out for the Stage 2 evaluation)
Teacher: the pipeline's default 20-step DPM-Solver++, CFG 4.5, 1024x1024, bf16.
Stored per shard: final latents (fp16), T5 prompt embeddings + masks (bf16), prompts, seeds;
for the first --traj train prompts also the full latent trajectory (for selector masks / Delta^3).
"""
import argparse
import json
import random
import zipfile
from pathlib import Path

import torch

from .upstream import ROOT

REPO = "PixArt-alpha/PixArt-XL-2-1024-MS"
COCO = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
OUT = ROOT / "artifacts/pixart_data"


def captions(split, n, seed=6220):
    z = ROOT / "artifacts/coco/annotations_trainval2017.zip"
    if not z.exists():
        import urllib.request
        z.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(COCO, z)
    name = f"annotations/captions_{'train' if split == 'train' else 'val'}2017.json"
    with zipfile.ZipFile(z) as f:
        ann = json.loads(f.read(name))["annotations"]
    first = {}
    for a in sorted(ann, key=lambda a: a["id"]):
        first.setdefault(a["image_id"], a["caption"].strip())
    items = sorted(first.items())
    random.Random(seed).shuffle(items)
    return [c for _, c in items[:n]]


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["train", "eval"], default="train")
    p.add_argument("--n", type=int, default=10_000)
    p.add_argument("--traj", type=int, default=1_000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--shard", type=int, default=512)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--cfg", type=float, default=4.5)
    args = p.parse_args()
    from diffusers import PixArtAlphaPipeline
    torch.backends.cuda.matmul.allow_tf32 = True
    pipe = PixArtAlphaPipeline.from_pretrained(REPO, torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    prompts = captions(args.split, args.n)
    offset = 2_000_000 if args.split == "train" else 3_000_000
    folder = OUT / args.split
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps(vars(args) | dict(repo=REPO, seed_offset=offset,
                                                                     sampler="pipeline default (DPM-Solver++)"), indent=2))
    for s0 in range(0, len(prompts), args.shard):
        path = folder / f"shard_{s0 // args.shard:04d}.pt"
        if path.exists():
            continue
        rec = dict(prompts=[], seeds=[], latents=[], embeds=[], masks=[], traj=[])
        for b0 in range(s0, min(s0 + args.shard, len(prompts)), args.batch):
            pr = prompts[b0:b0 + args.batch]
            seeds = list(range(offset + b0, offset + b0 + len(pr)))
            pe, pm, ne, nm = pipe.encode_prompt(pr, do_classifier_free_guidance=True, negative_prompt="",
                                                device="cuda", clean_caption=False, max_sequence_length=120)
            gens = [torch.Generator("cuda").manual_seed(s) for s in seeds]
            keep = args.split == "train" and b0 < args.traj
            states = []

            def cb(i, t, latents):  # legacy diffusers callback: called after every step
                states.append(latents.to(torch.float16).cpu())
            lat = pipe(prompt=None, negative_prompt=None, prompt_embeds=pe, prompt_attention_mask=pm, negative_prompt_embeds=ne,
                       negative_prompt_attention_mask=nm, num_inference_steps=args.steps, guidance_scale=args.cfg,
                       generator=gens, output_type="latent", height=1024, width=1024,
                       callback=cb if keep else None, callback_steps=1, use_resolution_binning=False).images
            rec["prompts"] += pr
            rec["seeds"] += seeds
            rec["latents"].append(lat.to(torch.float16).cpu())
            rec["embeds"].append(pe.cpu())
            rec["masks"].append(pm.cpu())
            if keep:
                rec["traj"].append(torch.stack(states, 1))
        out = dict(prompts=rec["prompts"], seeds=rec["seeds"], latents=torch.cat(rec["latents"]),
                   embeds=torch.cat(rec["embeds"]), masks=torch.cat(rec["masks"]),
                   traj=torch.cat(rec["traj"]) if rec["traj"] else None)
        torch.save(out, path)
        print(f"{args.split}: saved {path.name} ({len(out['prompts'])} prompts)", flush=True)


if __name__ == "__main__":
    main()
