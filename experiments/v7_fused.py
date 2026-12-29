"""Interleave optical evidence time with the reference. No query information enters either path."""
import os
import sys
import time
import torch
from experiments.v7_map import ROOT,setup,source,run,emit,read
from experiments.v7_peel import initial,PROBES
from splatgain.v5_wire import decode
from splatgain.v7_peel import observe as baseline
from splatgain.v7_patch import witness
from splatgain.v7_fused import observe as direct
from splatgain.v7_interval import select


@torch.inference_mode()
def measure(s):
    setup()
    torch.cuda.set_per_process_memory_fraction(.255)
    c,z,k,T,_=source(s,"direct")
    g=torch.tensor(decode(initial(s)[0]),device="cuda")
    rgb=torch.tensor(c,device="cuda").contiguous()
    depth=torch.tensor(z.astype("f")/5000.,device="cuda")
    def call(kind):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=time.monotonic()
        if kind=="fused":
            obs,aux=direct(rgb,depth,k,T,g)
        else:
            obs=baseline(rgb,depth,k,T,g,maximum=14).half().float()
            aux=witness(rgb.float()/255.,depth,k,T,obs).half().float()
        torch.cuda.synchronize()
        elapsed=time.monotonic()-start
        peak=torch.cuda.max_memory_allocated()
        # Capture integer decisions and only fields used in their comparisons.
        series=[]
        for mode in ("cross","both","interval"):
            opening=0
            for i in range(0,len(rgb),4):
                sl=slice(i,i+4)
                _,mask,_,_=select(obs[sl],aux[sl],mode)
                opening+=int(mask.sum())
            series.append(opening)
        narrow=[]
        for i in range(0,len(rgb),4):
            sl=slice(i,i+4)
            _,opened,face,_=select(obs[sl],aux[sl],"cross")
            narrow.append(torch.stack([obs[sl,...,0],obs[sl,...,1],obs[sl,...,8],obs[sl,...,9],
               obs[sl,...,10],opened.float(),face.float()],-1).half().cpu())
        return elapsed,peak,series,torch.cat(narrow)
    reference=None
    rows=[]
    for j in range(3):
        for name in (("reference","fused")if j%2==0 else ("fused","reference")):
            seconds,peak,counts,data=call(name)
            if reference is None:
                reference=data
            assert data.shape==reference.shape
            total=torch.zeros(7,dtype=torch.int64)
            for a,b in zip(data.split(4),reference.split(4)):
                total+=(a!=b).sum((0,1,2))
            rows.append(dict(scene=s,kind=name,rep=j,seconds=seconds,peak=peak,pixels=len(rgb)*z.shape[1]*z.shape[2],
                cross=counts[0],both=counts[1],interval=counts[2],
                **dict(zip(("near_changes","far_changes","possible_changes","known_changes","ratio_changes",
                      "open_changes","wall_changes"),total.tolist()))))
            print(s,j,name,round(seconds,5),peak,counts,total.tolist())
            del data
    emit.save("fused_"+s,rows)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        measure(sys.argv[1])
    else:
        run("fused",{s:(set(),"v7_fused",[s],[f"results/fused_{s}.csv"])for s in PROBES},2)
        emit.save("fused",[q for s in PROBES for q in read(ROOT/"results"/f"fused_{s}.csv")])
