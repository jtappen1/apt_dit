import json, torch
from pathlib import Path
import apt_dit.mixed_pixart_eval as E
from apt_dit.mixed_pixart import MixedPatchPixArt, load_teacher
tmp = Path("artifacts/pixart_evaltest"); tmp.mkdir(parents=True, exist_ok=True)
ck = tmp / "adapter.pt"
if not ck.exists():
    m = MixedPatchPixArt(load_teacher(), rank=32, grad_ckpt=False)
    torch.save(dict(adapter=m.adapter_state(), rank=32, step=0), ck); del m
E.CKPT, E.EVAL, E.OUT, E.ART, E.N_EVAL, E.CAL = ck, Path("artifacts/pixart_data/train"), tmp / "res", tmp / "art", 16, range(16, 32)
E.jdump(E.OUT / "calibration.json", {a: [dict(tau=0.02, tokens=3600.0), dict(tau=0.06, tokens=2000.0)] for a in ("temporal", "joint")})
class A: arms = "teacher20,fine_token,teacher10,joint_T2400,joint_random_T2400,temporal_T2400,spatial_T2400,spatial_random_T2400,uniform4"
E.sweep(A)
E.flops(A)
class B: arms = "teacher20,teacher10,joint_T2400,spatial_T2400"
E.latency(B)
E.report(A)
