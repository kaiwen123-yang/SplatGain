"""Repeat identical in-memory predictions after an invalid fixed-action experiment.

No teacher, reference or held-out image is loaded. The deterministic setting is
a sensitivity check and is not used to replace the original training records.
"""
from pathlib import Path
import os
import sys
import cv2
import torch
from experiments.v3bl_eval import (TRACKS,source,old,OUT,ROOT,form,packet,ray_table,restore,
                                  SEEDS,publish,read,bound)


@torch.no_grad()
def one(s):
    raw,meta=source(TRACKS["raw"]/"external"/s)
    data=old.sensors(raw)
    src=old.construct(data)
    item=old.example(data,source=src)
    board=old.Board(**item["board"])
    optical=packet(ray_table(item,data.depth.cpu().numpy().reshape(-1,120,160),workers=2),"cuda")
    c=form(data,src,board)
    rows=[]
    for seed in SEEDS:
        net,identifier=restore("joint",seed)
        for stable in (False,True):
            torch.use_deterministic_algorithms(stable)
            first=None
            for k in range(12):
                with torch.autocast("cuda",torch.bfloat16):
                    x,u,aux=net(board,item["features"],optical,c,temperature=.4,hard=True)
                values=aux["scores"]
                if first is None:
                    first=(x,u,values)
                ref,a,b=first
                mask=torch.isfinite(b)
                assert torch.equal(mask,torch.isfinite(values))
                margin=b.topk(2,dim=1).values
                gap=margin[:,0]-margin[:,1]
                flag=(a!=u).any(1)
                error=float((values[mask]-b[mask]).abs().max())
                mismatch=int(flag.sum())
                if mismatch:
                    assert float(gap[flag].max())<=2.*error+1.e-5
                for f in ("anchor_pose","fixed_pose","zero_pose","no_return"):
                    X,A=bound(f,c,ref,a)
                    assert torch.equal(X,ref) if f=="no_return" else torch.equal(A,a)
                rows.append(dict(scene=s,seed=seed,setting="deterministic" if stable else "ordinary",
                     repeat=k,model=identifier,sensor=meta["sensor"],candidates=old.tensor_id(src.owner),
                     action=old.tensor_id(u),pose=old.tensor_id(x),changed=mismatch,total=len(u),
                     max_gap=float(gap[flag].max()) if mismatch else 0.,
                     max_finite_score=error,max_motion_coordinate=float(abs(ref-x).max())))
            print(s,seed,stable,sum(q["changed"] for q in rows[-12:]),flush=True)
            torch.use_deterministic_algorithms(False)
    publish(ROOT,"repeats_"+s,rows)


if __name__=="__main__":
    assert __debug__ and os.environ.get("CUBLAS_WORKSPACE_CONFIG")==":4096:8"
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.135)
    if sys.argv[1]=="combine":
        data=[x for s in old.DEV for x in read(ROOT/("repeats_"+s+".csv"))]
        assert len({(r["scene"],r["seed"],r["setting"],r["repeat"]) for r in data})==len(data)==288
        publish(OUT,"repeats",data)
    else:
        assert sys.argv[1] in old.DEV
        one(sys.argv[1])
