"""Check visibility against two disjoint write groups; no held-out RGB-D is used."""
import json
import os
import sys
import numpy as np
import torch
from experiments.v7_map import ROOT,setup,source,PRIVATE,run,emit,sha,atomic,MODES,read
from experiments.v7_partition import load,PROBES
from experiments.v5_summary import verify_group
from experiments.v5_data import OLD
from splatgain.v5_wire import decode
from splatgain.v7_visits import summarize,votes

STORE=ROOT/"observation_folds"
TAGS=("old","front","rear","holes","birth")


def split(s,n):
    if s in PRIVATE:
        from experiments.v4_sources import legacy
        with legacy():
            from experiments.v3j_protocol import lap,queries
            query=set(queries(int(s[-1])))
            table=read(OLD/"corridor"/s[-1]/"mav0/rgb0/data.csv")
            frame=[int(r["filename"][:6])for r in table]
            ids=np.array([lap(k)for k in frame])
            assert set(ids)=={1,2,3}-{int(s[-1])}and len(ids)==n and query.isdisjoint(frame)
            return (ids!=ids[0]).astype("i")
    # The other streams have no independent traversals. Use chronological halves.
    return (np.arange(n)>=n//2).astype("i")


def inspect(s,m):
    c,z,k,T,_=source(s,m)
    raw,x,y,ids,h0,h1=load(s,m)
    cloud=decode(raw)
    f=torch.tensor(cloud,device="cuda")
    rgb=torch.tensor(c,device="cuda").contiguous()
    d=torch.tensor(z.astype("f")/5000.,device="cuda")
    groups=split(s,len(d))
    result=votes(f,k,T,d,rgb,groups)
    folder=STORE/m/s
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/"visits.pt"
    torch.save(result.cpu(),path.with_suffix(".part"))
    path.with_suffix(".part").replace(path)
    rows=aggregate(s,m,x,y,ids,result,groups)
    atomic(folder/"seal.json",dict(before=h0,after=h1,file=sha(path),rows=rows))
    print(s,m,len(x),len(d),int(groups.sum()))


def aggregate(s,m,x,y,ids,result,groups):
    labels=summarize(result)
    count=result.view(len(x),2,12).sum(1)
    rows=[]
    for index,name in enumerate(("original",*TAGS)):
        take=(x>0)if index==0 else ((y>0)&(ids==index-1))
        idx=torch.as_tensor(take,device=result.device)
        amount=count[idx].sum(0,dtype=torch.float64).tolist()
        rows.append(dict(scene=s,mode=m,part=name,frames=len(groups),second=int(groups.sum()),points=int(idx.sum()),
              projected=int(amount[0]),measured=int(amount[1]),hit=int(amount[2]),far=int(amount[3]),occluded=int(amount[4]),
              clear=int(amount[5]),patch=int(amount[6]),agree_color=int(amount[7]),
              **{key:int(flags[idx].sum())for key,flags in labels.items()}))
    return rows


def restore(s,m):
    p=STORE/m/s
    rec=json.loads((p/"seal.json").read_text())
    assert sha(p/"visits.pt")==rec["file"]
    raw,x,y,ids,h0,h1=load(s,m)
    assert h0==rec["before"]and h1==rec["after"]
    v=torch.load(p/"visits.pt",map_location="cuda",weights_only=True)
    assert v.shape==(len(ids),2,12)
    return raw,x,y,ids,v


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        setup()
        torch.cuda.set_per_process_memory_fraction(.06)
        inspect(*sys.argv[1:])
    else:
        verify_group(ROOT,"route_eval",76)
        jobs={m+"_"+s:(set(),"v7_visits",[s,m],[f"observation_folds/{m}/{s}/seal.json",
              f"observation_folds/{m}/{s}/visits.pt"])for s in PROBES for m in MODES}
        run("observation_folds",jobs,2)
        emit.save("visits",[r for m in MODES for s in PROBES for r in
                    json.loads((STORE/m/s/"seal.json").read_text())["rows"]])
