"""Two-by-two fixed-ray audit. No map output and no evaluation image."""
import os
import sys
import torch
import numpy as np
from experiments.v7_neighborhood import (SCENES,MODES,load,sparse,source,selection,split,
        project,emit,run,setup,ROOT)
from experiments.v4_sources import read
from experiments.v5_summary import verify_group

STAGE="neighbor_cross"


@torch.inference_mode()
def check(s,m):
    setup()
    torch.cuda.set_per_process_memory_fraction(.054)
    c,z,k,T,_=source(s,m)
    idx=selection(split(s,len(T)))
    selected={"sparse":sparse(s,m)[0],"all":load(s,m)[0]}
    rows=[]
    for bank in selected:
        mask=idx if bank=="sparse"else np.arange(len(T))
        use=torch.arange(len(idx),device="cuda")if bank=="sparse"else torch.tensor(idx,device="cuda")
        d=torch.tensor(z[mask].astype("f")/5000.,device="cuda")
        rgb=torch.tensor(c[mask],device=d.device).contiguous()
        poses=d.new_tensor(T[mask])
        decisions={k:[]for k in selected}
        for left in use.split(3):
            p=project(d,rgb,k,poses,poses[left],left,omit=True)
            pos=len(decisions[bank])*3
            sl=slice(pos,pos+len(left))
            for key,packet in selected.items():
                px=packet["px"][sl].long()
                rays=p.flatten(1,2)[torch.arange(len(p),device=d.device)[:,None,None],px]
                decisions[key].append(rays.half())
        for where,parts in decisions.items():
            p=torch.cat(parts)
            if where==bank:
                assert torch.equal(p,selected[where]["levels"])
            p=p.float()
            num=p[...,1]
            near=(p[...,2]>.2)
            far=p[...,5]>p[...,2]+.1
            both=near&(p[...,8]>0)&(p[...,9]>0)
            rows.append(dict(scene=s,mode=m,bank=bank,selection=where,samples=num.numel(),
                any=int((num>0).sum()),pairs=int((num>=2).sum()),near=int(near.sum()),
                far=int(far.sum()),both_sides_in_time=int(both.sum())))
    emit.save(STAGE+"_"+m+"_"+s,rows)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        s,m=sys.argv[1:]
        assert s in SCENES and m in MODES
        check(s,m)
    else:
        verify_group(ROOT,"all_neighbors",10)
        jobs={m+"_"+s:(set(),"v7_neighbor_cross",[s,m],[f"results/{STAGE}_{m}_{s}.csv"])
              for m in MODES for s in SCENES}
        run(STAGE,jobs,3)
        emit.save(STAGE,[q for m in MODES for s in SCENES for q in read(ROOT/f"results/{STAGE}_{m}_{s}.csv")])
