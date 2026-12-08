"""Sanity checks for MixedPatchPixArt (run on GPU)."""
import time
import torch
from apt_dit.mixed_pixart import MixedPatchPixArt, load_teacher, size_positions, tokens_for

torch.manual_seed(0)
base = load_teacher()
m = MixedPatchPixArt(base, rank=32).cuda()
print("trainable params:", sum(p.numel() for p in m.trainable_parameters()))
pe = base.pos_embed.pos_embed[0].float()
print("fine pos max err:", (size_positions(1152, 2).cuda() - pe).abs().max().item())
B = 2
x = torch.randn(B, 4, 128, 128, device="cuda", dtype=torch.bfloat16)
t = torch.tensor([999, 300], device="cuda")
enc = torch.randn(B, 120, 4096, device="cuda", dtype=torch.bfloat16)
mask = torch.zeros(B, 120, device="cuda"); mask[:, :12] = 1
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    ref = m.teacher(x, t, enc, mask).float()
    # force the token path with an all-fine layout (bypass shortcut): perturb check via p=2-only keep
    lay = torch.full((B, 16, 16), 2, device="cuda")
    lay1 = lay.clone(); lay1[0, 0, 0] = 4   # image 0 one coarse block -> token path; image 1 all fine (padded)
    out = m(x, t, enc, mask, lay1).float()
    print("all-fine image through token path (padded batch) rel err:",
          ((out[1] - ref[1]).norm() / ref[1].norm()).item())
    far = torch.ones(128, 128, dtype=torch.bool, device="cuda"); far[:24, :24] = False
    print("image0 far-from-coarse region rel diff vs teacher:",
          ((out[0][:, far] - ref[0][:, far]).norm() / ref[0][:, far].norm()).item())
    for p in (4, 8):
        L = torch.full((B, 16, 16), p, device="cuda")
        o = m(x, t, enc, mask, L).float()
        print(f"uniform{p}: tokens {tokens_for(L).tolist()} finite={bool(torch.isfinite(o).all())} "
              f"eps rel err vs teacher {((o[:, :4]-ref[:, :4]).norm()/ref[:, :4].norm()).item():.3f}")
# training-step memory/speed probe
m.train()
opt = torch.optim.AdamW(m.trainable_parameters(), lr=1e-4)
for bs in (8, 16):
    xb = torch.randn(bs, 4, 128, 128, device="cuda"); tb = torch.randint(0, 1000, (bs,), device="cuda")
    eb = torch.randn(bs, 120, 4096, device="cuda", dtype=torch.bfloat16); mb = torch.ones(bs, 120, device="cuda")
    L = torch.randint(0, 3, (bs, 16, 16), device="cuda"); L = torch.tensor([2, 4, 8], device="cuda")[L]
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); s = time.time()
    for _ in range(3):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            tgt = m.teacher(xb, tb, eb, mb).float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pr = m(xb, tb, eb, mb, L).float()
        loss = torch.nn.functional.mse_loss(pr[:, :4], tgt[:, :4])
        opt.zero_grad(); loss.backward(); opt.step()
    torch.cuda.synchronize()
    print(f"batch {bs}: {(time.time()-s)/3:.2f} s/step, peak {torch.cuda.max_memory_allocated()/1e9:.1f} GB, loss {loss.item():.4f}")
