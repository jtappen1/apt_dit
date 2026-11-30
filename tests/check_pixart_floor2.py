import torch
from apt_dit.mixed_pixart import MixedPatchPixArt, load_teacher
sh = torch.load("artifacts/pixart_data/train/shard_0002.pt", map_location="cpu", weights_only=False)
m = MixedPatchPixArt(load_teacher(), rank=32, grad_ckpt=False).cuda().to(torch.bfloat16).eval(); b = m.base
B = 2; x = (sh["latents"][:B].cuda().float() + torch.randn(B, 4, 128, 128, device="cuda")).to(torch.bfloat16)
e = sh["embeds"][:B].cuda(); mk = sh["masks"][:B].cuda(); t = torch.full((B,), 500, device="cuda")
d = lambda u, v: (u.float() - v.float()).abs().max().item()
with torch.no_grad():
    h_t = b.pos_embed(x)
    h_m = (b.pos_embed.proj(x).flatten(2).transpose(1, 2) + b.pos_embed.pos_embed).to(x.dtype)
    print("embed", d(h_t, h_m), h_t.dtype)
    temb, emb_t, enc, bias = m.conditioning(B, t, e, mk, x.dtype)
    added = dict(resolution=torch.tensor([[1024., 1024.]], device="cuda", dtype=x.dtype).expand(B, 2), aspect_ratio=torch.ones(B, 1, device="cuda", dtype=x.dtype))
    temb2, emb2 = b.adaln_single(t, added, batch_size=B, hidden_dtype=x.dtype)
    print("temb", d(temb, temb2), temb.dtype)
    enc_t = b.caption_projection(e).view(B, -1, 1152)
    ebias = ((1 - mk.to(x.dtype)) * -10000.0).unsqueeze(1)
    blk = b.transformer_blocks[0]
    out_t = blk(h_t, encoder_hidden_states=enc_t, encoder_attention_mask=ebias, timestep=temb2)
    coarse = torch.zeros(B, 4096, 1, device="cuda", dtype=x.dtype)
    out_m = m._block(0, h_m, temb, enc, bias, coarse, None)
    print("block0", d(out_t, out_m))
    # sub-steps
    sh_msa, sc_msa, g_msa, sh_mlp, sc_mlp, g_mlp = (blk.scale_shift_table[None] + temb.reshape(B, 6, -1)).chunk(6, 1)
    n = blk.norm1(h_t) * (1 + sc_msa) + sh_msa
    a_t = blk.attn1(n)
    a1 = blk.attn1; H = 16
    q = a1.to_q(n).view(B, -1, H, 72).transpose(1, 2); k = a1.to_k(n).view(B, -1, H, 72).transpose(1, 2); v = a1.to_v(n).view(B, -1, H, 72).transpose(1, 2)
    a_m = a1.to_out[0](torch.nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, -1, 1152))
    print("attn1", d(a_t, a_m), "processor", type(a1.processor).__name__)
    print("lora zero-add check", d(a1.to_q(n), m._lin(a1.to_q, m.lora[0]["q"], n, coarse)))
    x1 = h_t + g_msa * a_t
    c_t = blk.attn2(x1, encoder_hidden_states=enc_t, attention_mask=ebias)
    a2 = blk.attn2; L = enc.shape[1]
    q = a2.to_q(x1).view(B, -1, H, 72).transpose(1, 2)
    k = a2.to_k(enc).view(B, L, H, 72).transpose(1, 2); v = a2.to_v(enc).view(B, L, H, 72).transpose(1, 2)
    c_m = a2.to_out[0](torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=bias).transpose(1, 2).reshape(B, -1, 1152))
    print("enc same", d(enc, enc_t), "attn2", d(c_t, c_m))
    eb = a2.prepare_attention_mask(ebias, L, B).view(B, H, -1, L)
    print("bias same", d(eb, bias), eb.shape, bias.shape, eb.dtype, bias.dtype)
    x2 = x1 + c_t
    n2 = blk.norm2(x2) * (1 + sc_mlp) + sh_mlp
    print("ff", d(blk.ff(n2), blk.ff.net[2](torch.nn.functional.gelu(blk.ff.net[0].proj(n2), approximate="tanh"))))
    manual = x2 + g_mlp * blk.ff(n2)
    print("manual-vs-diffusers", d(manual, out_t), "manual-vs-mine", d(manual, out_m))
    # replicate my block line by line
    lo = m.lora[0]
    nm_ = blk.norm1(h_m) * (1 + sc_msa) + sh_msa
    print("n same", d(nm_, n))
    xa = h_m + g_msa * m._lin(a1.to_out[0], lo["o"], a_m, coarse)
    print("x1 mine-vs", d(xa, x1))
    cap = {}
    hk = [blk.attn1.register_forward_hook(lambda mod, i, o: cap.__setitem__("a1", (i[0], o))),
          blk.attn2.register_forward_hook(lambda mod, i, o: cap.__setitem__("a2", (i[0], o))),
          blk.ff.register_forward_hook(lambda mod, i, o: cap.__setitem__("ff", (i[0], o)))]
    blk(h_t, encoder_hidden_states=enc_t, encoder_attention_mask=ebias, timestep=temb2)
    for h in hk: h.remove()
    print("a1 in", d(cap["a1"][0], n), "a1 out", d(cap["a1"][1], a_t))
    print("a2 in", d(cap["a2"][0], x1), "a2 out", d(cap["a2"][1], c_t))
    print("ff in", d(cap["ff"][0], n2))
    print("dtypes", cap["a1"][0].dtype, g_msa.dtype, sc_msa.dtype, blk.scale_shift_table.dtype, temb2.dtype)
    r1 = blk.attn2(x1, encoder_hidden_states=enc_t, attention_mask=ebias)
    r2 = blk.attn2(x1, encoder_hidden_states=enc_t, attention_mask=ebias)
    r3 = blk.attn2(cap["a2"][0], encoder_hidden_states=enc_t, attention_mask=ebias)
    print("attn2 repeat", d(r1, r2), "with block-input tensor", d(r1, r3), cap["a2"][0].stride(), x1.stride(), cap["a2"][0].is_contiguous())
    from torch.nn.attention import sdpa_kernel, SDPBackend
    for be in (SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH, SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION):
        try:
            with sdpa_kernel(be):
                o1 = blk(h_t, encoder_hidden_states=enc_t, encoder_attention_mask=ebias, timestep=temb2)
                o2 = m._block(0, h_m, temb, enc, bias, coarse, None)
            print(be, "block diff", d(o1, o2))
        except Exception as ex:
            print(be, "unsupported", str(ex)[:80])
