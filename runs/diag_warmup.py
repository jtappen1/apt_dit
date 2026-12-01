import time, json, torch
from apt_dit.mixed_pixart_eval import load_model, eval_data, arm_specs, OUT
from apt_dit.mixed_pixart import null_text
from apt_dit.mixed_pixart_sample import sample
torch.backends.cuda.matmul.allow_tf32 = True
model,_ = load_model(); data = eval_data(); ne,nm = (t.cuda() for t in null_text())
spec = arm_specs(json.loads((OUT/"calibration.json").read_text()))["joint_T1600"]
def one(j): sample(model,[data["seeds"][j]],data["embeds"][j:j+1].cuda(),data["masks"][j:j+1].cuda(),ne,nm,arm="joint",tau=spec["tau"])
for p in range(3):
    ts=[]
    for j in range(16):
        torch.cuda.synchronize(); t=time.time(); one(j); torch.cuda.synchronize(); ts.append(time.time()-t)
    print("pass",p,"mean %.3f"%(sum(ts)/16),["%.2f"%x for x in ts],flush=True)
# same, different prompts after 3 passes
ts=[]
for j in range(16,32):
    torch.cuda.synchronize(); t=time.time(); one(j); torch.cuda.synchronize(); ts.append(time.time()-t)
print("new prompts mean %.3f"%(sum(ts)/16),["%.2f"%x for x in ts])
