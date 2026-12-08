"""Stage 1: one shared mixed-patch PixArt-alpha 1024 (port of mixed.py to a text-conditioned DiT).

Same representation as the DiT-S/256 study:
- the 128x128x4 latent is split into G=16x16 blocks of 8x8 latent cells; block b at step t is
  tokenized with p in {2,4,8} -> 16 / 4 / 1 tokens; 4096 tokens when all-fine;
- p=2 reuses the frozen PatchEmbed and proj_out; p=4/8 get their own embed (init: pretrained conv
  applied to the average-pooled patch) and de-embed (init: nearest-upsampled pretrained head);
- coarse tokens get a learned size embedding and sin-cos positions evaluated at their exact centres
  (same coordinate convention as diffusers' PatchEmbed, interpolation_scale = 2);
- rank-r LoRA on self-attn q/k/v/out, cross-attn q/out and both MLP linears, applied token-wise to
  coarse tokens only: an all-fine layout runs the frozen teacher exactly;
- coarse regions: explicit noise skip eps = sqrt(1-ab) x_t + sqrt(ab) h, plus a zero-initialised
  fine-grid decoder that reads the coarse trunk feature and the frozen fine patch embedding of x_t.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

SIZES = (2, 4, 8)
REPO = "PixArt-alpha/PixArt-XL-2-1024-MS"
LAT = 128        # latent side
FG = LAT // 2    # fine-token grid side (64)
G = LAT // 8     # blocks per side (16)


def sincos(dim, centers):
    """diffusers 2D sin-cos at fine-grid coordinates `centers` (already divided by interp. scale)."""
    from diffusers.models.embeddings import get_2d_sincos_pos_embed_from_grid
    c = torch.as_tensor(centers, dtype=torch.float32)
    grid = torch.stack(torch.meshgrid(c, c, indexing="xy"), 0).reshape(2, 1, len(c), len(c))
    return get_2d_sincos_pos_embed_from_grid(dim, grid, output_type="pt").float()


def size_positions(dim, p, interp=2.0):
    s = p // 2
    n = FG // s
    centers = (torch.arange(n, dtype=torch.float64) * s + (s - 1) / 2) / interp
    return sincos(dim, centers)


def tokens_for(layout):
    return (64 // layout.long().square()).flatten(1).sum(1)


class TokenLoRA(nn.Module):
    def __init__(self, layer, rank):
        super().__init__()
        self.a = nn.Parameter(torch.empty(rank, layer.in_features))
        self.b = nn.Parameter(torch.zeros(layer.out_features, rank))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x, coarse):
        return F.linear(F.linear(x, self.a.to(x.dtype)), self.b.to(x.dtype)) * coarse


class FineDecoder(nn.Module):
    def __init__(self, width, cout, hidden=256):
        super().__init__()
        self.inp = nn.Conv2d(2 * width, hidden, 1)
        self.cond = nn.Linear(width, hidden)
        self.mid = nn.Conv2d(hidden, hidden, 3, padding=1)
        self.out = nn.Conv2d(hidden, 4 * cout, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, coarse_feats, fine_emb, c):
        h = self.inp(torch.cat([coarse_feats, fine_emb], 1)) + self.cond(F.silu(c))[:, :, None, None]
        h = self.mid(F.silu(h))
        return self.out(F.silu(h))


def load_teacher(device="cuda", dtype=torch.bfloat16):
    from diffusers import PixArtTransformer2DModel
    m = PixArtTransformer2DModel.from_pretrained(REPO, subfolder="transformer", torch_dtype=dtype)
    return m.to(device).eval().requires_grad_(False)


def alphas_cumprod():
    betas = torch.linspace(1e-4, 0.02, 1000, dtype=torch.float64)  # scheduler config: linear
    return torch.cumprod(1 - betas, 0).float()


class MixedPatchPixArt(nn.Module):
    def __init__(self, base, rank=32, grad_ckpt=True):
        super().__init__()
        self.base = base.requires_grad_(False)
        cfg = base.config
        d = cfg.num_attention_heads * cfg.attention_head_dim
        self.width, self.heads, self.cout, self.cin = d, cfg.num_attention_heads, cfg.out_channels, cfg.in_channels
        self.grad_ckpt = grad_ckpt
        self.embed, self.deembed, self.size_id = nn.ModuleDict(), nn.ModuleDict(), nn.ParameterDict()
        w2, b2 = base.pos_embed.proj.weight.float(), base.pos_embed.proj.bias.float()
        hw, hb = base.proj_out.weight.float(), base.proj_out.bias.float()
        with torch.no_grad():
            for p in SIZES[1:]:
                f = p // 2
                conv = nn.Conv2d(self.cin, d, p, p)
                conv.weight.copy_(w2.repeat_interleave(f, 2).repeat_interleave(f, 3) / (f * f))
                conv.bias.copy_(b2)
                self.embed[str(p)] = conv
                lin = nn.Linear(d, p * p * self.cout)
                ow, ob = hw.reshape(2, 2, self.cout, d), hb.reshape(2, 2, self.cout)
                lin.weight.copy_(ow.repeat_interleave(f, 0).repeat_interleave(f, 1).reshape(-1, d))
                lin.bias.copy_(ob.repeat_interleave(f, 0).repeat_interleave(f, 1).reshape(-1))
                self.deembed[str(p)] = lin
                self.size_id[str(p)] = nn.Parameter(torch.zeros(d))
                self.register_buffer(f"pos{p}", size_positions(d, p)[None], persistent=False)
        self.decoder = FineDecoder(d, self.cout)
        self.lora = nn.ModuleList()
        names = dict(q="attn1.to_q", k="attn1.to_k", v="attn1.to_v", o="attn1.to_out.0",
                     cq="attn2.to_q", co="attn2.to_out.0", fc1="ff.net.0.proj", fc2="ff.net.2")
        if rank:
            for blk in base.transformer_blocks:
                self.lora.append(nn.ModuleDict({k: TokenLoRA(blk.get_submodule(v), rank) for k, v in names.items()}))
        self.register_buffer("ab", alphas_cumprod(), persistent=False)
        self._off = {2: 0, 4: FG * FG, 8: FG * FG + (FG // 2) ** 2}
        self.ncand = FG * FG + (FG // 2) ** 2 + (FG // 4) ** 2

    def trainable_parameters(self):
        return [p for n, p in self.named_parameters() if p.requires_grad and not n.startswith("base.")]

    def adapter_state(self):
        return {k: v for k, v in self.state_dict().items() if not k.startswith("base.")}

    @staticmethod
    def keep_mask(layout):
        parts = []
        for p in SIZES:
            per = 8 // p
            parts.append((layout == p).repeat_interleave(per, 1).repeat_interleave(per, 2).flatten(1))
        return torch.cat(parts, 1)

    @staticmethod
    def _lin(layer, lo, x, coarse):
        y = F.linear(x, layer.weight, layer.bias)
        return y if lo is None else y + lo(x, coarse)

    def _block(self, i, x, temb, enc, enc_bias, coarse, mask):
        blk = self.base.transformer_blocks[i]
        lo = self.lora[i] if len(self.lora) else {}
        g = lambda k: lo[k] if k in lo else None  # noqa: E731
        B, N, d = x.shape
        h = self.heads
        sh_msa, sc_msa, gate_msa, sh_mlp, sc_mlp, gate_mlp = (blk.scale_shift_table[None] + temb.reshape(B, 6, -1)).chunk(6, 1)
        n = blk.norm1(x) * (1 + sc_msa) + sh_msa
        a1 = blk.attn1
        q = self._lin(a1.to_q, g("q"), n, coarse).view(B, N, h, -1).transpose(1, 2)
        k = self._lin(a1.to_k, g("k"), n, coarse).view(B, N, h, -1).transpose(1, 2)
        v = self._lin(a1.to_v, g("v"), n, coarse).view(B, N, h, -1).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(B, N, d)
        x = x + gate_msa * self._lin(a1.to_out[0], g("o"), a, coarse)
        a2 = blk.attn2
        q = self._lin(a2.to_q, g("cq"), x, coarse).view(B, N, h, -1).transpose(1, 2)
        L = enc.shape[1]
        k = F.linear(enc, a2.to_k.weight, a2.to_k.bias).view(B, L, h, -1).transpose(1, 2)
        v = F.linear(enc, a2.to_v.weight, a2.to_v.bias).view(B, L, h, -1).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=enc_bias).transpose(1, 2).reshape(B, N, d)
        x = x + self._lin(a2.to_out[0], g("co"), a, coarse)
        n = blk.norm2(x) * (1 + sc_mlp) + sh_mlp
        f = F.gelu(self._lin(blk.ff.net[0].proj, g("fc1"), n, coarse), approximate="tanh")
        return x + gate_mlp * self._lin(blk.ff.net[2], g("fc2"), f, coarse)

    def conditioning(self, B, t, enc, enc_mask, dtype):
        b = self.base
        added = None
        if b.use_additional_conditions:
            added = dict(resolution=torch.tensor([[1024., 1024.]], device=t.device, dtype=dtype).expand(B, 2),
                         aspect_ratio=torch.ones(B, 1, device=t.device, dtype=dtype))
        temb, emb_t = b.adaln_single(t, added, batch_size=B, hidden_dtype=dtype)
        enc = b.caption_projection(enc).view(B, -1, self.width)
        bias = ((1 - enc_mask.to(dtype)) * -10000.0)[:, None, :]  # as diffusers: [B,1,L] -> repeat heads -> [B,H,1,L]
        bias = bias.repeat_interleave(self.heads, 0).view(B, self.heads, -1, bias.shape[-1])
        return temb, emb_t, enc, bias

    def teacher(self, x, t, enc, enc_mask):
        added = None
        B = len(x)
        if self.base.use_additional_conditions:
            added = dict(resolution=torch.tensor([[1024., 1024.]], device=x.device, dtype=x.dtype).expand(B, 2),
                         aspect_ratio=torch.ones(B, 1, device=x.device, dtype=x.dtype))
        return self.base(x, encoder_hidden_states=enc, encoder_attention_mask=enc_mask, timestep=t,
                         added_cond_kwargs=added, return_dict=False)[0]

    def forward(self, x, t, enc, enc_mask, layout=None, force=False):
        """x [B,4,128,128]; t [B] int; enc [B,L,4096] T5; enc_mask [B,L]; layout [B,16,16] in {2,4,8}."""
        if layout is None or (not force and bool((layout == 2).all())):
            return self.teacher(x, t, enc, enc_mask)
        b = self.base
        B = len(x)
        dtype = x.dtype
        fine_emb = b.pos_embed.proj(x).flatten(2).transpose(1, 2)           # [B,4096,d] (no position)
        cands = [(fine_emb + b.pos_embed.pos_embed).to(dtype)]  # fp32 add then cast, exactly as PatchEmbed
        tags = [torch.zeros(FG * FG, device=x.device, dtype=dtype)]
        for p in SIZES[1:]:
            e = self.embed[str(p)](x).flatten(2).transpose(1, 2)
            cands.append(e + getattr(self, f"pos{p}").to(dtype) + self.size_id[str(p)].to(dtype))
            tags.append(torch.ones(e.shape[1], device=x.device, dtype=dtype))
        cand = torch.cat(cands, 1)
        tag = torch.cat(tags)
        keep = self.keep_mask(layout)
        counts = keep.sum(1)
        nmax = int(counts.max())
        order = torch.argsort((~keep).to(torch.uint8), dim=1, stable=True)[:, :nmax]
        tok = cand.gather(1, order[..., None].expand(-1, -1, cand.shape[-1]))
        coarse = tag[order][..., None]
        valid = torch.arange(nmax, device=x.device)[None] < counts[:, None]
        mask = None if bool(valid.all()) else valid[:, None, None, :]
        temb, emb_t, enc, bias = self.conditioning(B, t, enc, enc_mask, dtype)
        for i in range(len(b.transformer_blocks)):
            if self.grad_ckpt and torch.is_grad_enabled():
                tok = checkpoint(self._block, i, tok, temb, enc, bias, coarse, mask, use_reentrant=False)
            else:
                tok = self._block(i, tok, temb, enc, bias, coarse, mask)
        full = tok.new_zeros(B, self.ncand + 1, tok.shape[-1])
        src = torch.where(valid, order, torch.full_like(order, self.ncand))
        full.scatter_(1, src[..., None].expand_as(tok), tok)
        full = full[:, :-1]
        shift, scale = (b.scale_shift_table[None] + emb_t[:, None]).chunk(2, 1)
        normed = b.norm_out(full) * (1 + scale) + shift
        d = self.width
        fmap = normed.new_zeros(B, d, FG, FG)
        for p in SIZES[1:]:
            lo, n = self._off[p], (LAT // p) ** 2
            g_, f = LAT // p, p // 2
            grid = normed[:, lo:lo + n].transpose(1, 2).reshape(B, d, g_, g_).repeat_interleave(f, 2).repeat_interleave(f, 3)
            sel = (layout == p).repeat_interleave(4, 1).repeat_interleave(4, 2)[:, None]
            fmap = torch.where(sel, grid, fmap)
        femb = fine_emb.transpose(1, 2).reshape(B, d, FG, FG)
        corr = self.decoder(fmap, femb, emb_t)
        corr = corr.reshape(B, 2, 2, self.cout, FG, FG).permute(0, 3, 4, 1, 5, 2).reshape(B, self.cout, LAT, LAT)
        out = x.new_zeros(B, self.cout, LAT, LAT)
        for p in SIZES:
            lo, n = self._off[p], (LAT // p) ** 2
            head = b.proj_out if p == 2 else self.deembed[str(p)]
            g_ = LAT // p
            pred = head(normed[:, lo:lo + n]).reshape(B, g_, g_, p, p, self.cout)
            pred = pred.permute(0, 5, 1, 3, 2, 4).reshape(B, self.cout, LAT, LAT)
            region = (layout == p).repeat_interleave(8, 1).repeat_interleave(8, 2)[:, None]
            if p != 2:
                pred = pred + corr
                ab = self.ab[t.long()].to(dtype)[:, None, None, None]
                eps = (1 - ab).sqrt() * x + ab.sqrt() * pred[:, :4]
                pred = torch.cat([eps, pred[:, 4:]], 1)
            out = torch.where(region, pred, out)
        return out


def null_text(path=None):
    """Empty-prompt T5 embedding + mask exactly as PixArtAlphaPipeline builds the CFG negative (cached)."""
    from .upstream import ROOT
    path = path or ROOT / "artifacts/pixart_data/null_embed.pt"
    if path.exists():
        d = torch.load(path, map_location="cpu", weights_only=True)
        return d["embed"], d["mask"]
    from diffusers import PixArtAlphaPipeline
    pipe = PixArtAlphaPipeline.from_pretrained(REPO, transformer=None, vae=None, torch_dtype=torch.bfloat16).to("cuda")
    with torch.no_grad():
        pe, pm, ne, nm = pipe.encode_prompt("x", do_classifier_free_guidance=True, negative_prompt="", device="cuda",
                                            clean_caption=False, max_sequence_length=120)
    d = dict(embed=ne[:1].cpu(), mask=nm[:1].cpu())
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(d, path)
    del pipe
    torch.cuda.empty_cache()
    return d["embed"], d["mask"]
