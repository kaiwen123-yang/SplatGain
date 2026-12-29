"""Keep the same eighteen update cameras. Search the actual source stream, omitting the centre frame."""
import os
import sys
import json
import torch
import numpy as np
from experiments.v7_real_packets import (selection,source,split,inputs,registration,observe,decode,
        setup,load as sparse,ROOT,run,sha,atomic,dump,emit,MODES)
from experiments.v7_partition_check import COR
from experiments.v5_summary import verify_group
from splatgain.v7_aperture import project,tiles,correspondences,VIEWS,samples,coefficients

STAGE="all_neighbors"
SCENES=("1_room","1_desk",*COR)
HERE=ROOT/STAGE


def support(packet):
    p=packet["levels"].float()
    v=packet["views"].float()
    near=p[...,2]>.2
    far=p[...,5]>p[...,2]+.10
    valid=v[...,1]>.5
    confirmed=valid&(v[...,2].abs()<1.75)
    rear=(v[...,28]>.5)&(v[...,29].abs()<1.75)
    return dict(samples=near.numel(),trusted=int(packet["trust"].sum()),any=int((p[...,1]>0).sum()),
            pairs=int((p[...,1]>=2).sum()),near=int(near.sum()),far=int(far.sum()),
            checks=int(valid.sum()),usable=int((confirmed.sum(-1)>=2).sum()),
            back=int((rear.sum(-1)>=2).sum()),two=int(((confirmed.sum(-1)>=2)&(rear.sum(-1)>=2)).sum()))


def observe_all(d,rgb,k,T,idx,ev):
    poses=d.new_tensor(T)
    order=torch.tensor(idx,device=d.device)
    results=[]
    ids=[]
    neighbors=[]
    for j in range(0,len(idx),3):
        where=order[j:j+3]
        Q=poses[where]
        points=project(d,rgb,k,poses,Q,where,omit=True)
        px=tiles(points)
        near,_=correspondences(poses,Q,where,VIEWS,omit=True)
        assert not (near==where[:,None]).any()
        a=torch.arange(len(px),device=d.device)[:,None,None]
        results.append(points.flatten(1,2)[a,px])
        neighbors.append(near.long())
        ids.append(px)
    keys,p,near=torch.cat(ids),torch.cat(results),torch.cat(neighbors)
    views=torch.stack([samples(d,rgb,ev,k,poses,poses[t],near[i],keys[i],p[i])for i,t in enumerate(idx)])
    assert torch.isfinite(views).all()and views.shape==(*keys.shape,VIEWS,59)
    return dict(px=keys.int(),levels=p,views=views)


@torch.inference_mode()
def build(s,m):
    setup()
    torch.cuda.set_per_process_memory_fraction(.118)
    c,z,k,T,points=source(s,m)
    groups=split(s,len(T))
    idx=selection(groups)
    initial,*_=inputs(s,m,len(points))
    before,rec=sparse(s,m)
    assert len(T)==rec["writes"]and len(idx)==rec["selected"]==18
    out=HERE/m/s
    out.mkdir(exist_ok=True,parents=True)
    old=torch.tensor(decode(initial),device="cuda")
    d=torch.tensor(z.astype("f")/5000.,device=old.device)
    rgb=torch.tensor(np.ascontiguousarray(c),device=old.device).contiguous()
    assert sum(groups[idx])==9
    ev,aux=observe(rgb,d,k,T,old,batch=3,compact=True)
    del aux
    x=observe_all(d,rgb,k,T,idx,ev)
    del ev
    x.update(coefficients(old,k,T[idx],d.shape[1:],x["px"],x["levels"],addresses=True))
    y=registration(old,k,T[idx],d[idx],rgb[idx],x["px"],x["levels"])
    # Same tracking prior from the original eighteen timestamps, even if very weak.
    y["links"]=before["links"]
    h=dump(out/"sensor.pt",dict(**x,**y))
    after=torch.load(out/"sensor.pt",weights_only=True,map_location="cuda")
    assert set(after)==set(before)
    assert all(after[b].shape==before[b].shape and after[b].dtype==before[b].dtype for b in after)
    assert torch.equal(after["links"],before["links"])
    info=dict(scene=s,mode=m,writes=len(T),slots=len(old),selected=len(idx),sensor=h,
             parent=rec["sensor"],first=9,second=9,peak=torch.cuda.max_memory_allocated())
    rows=[dict(scene=s,mode=m,bank=kind,writes=len(T),selected=len(idx),**support(b))
          for kind,b in (("sparse",before),("all",after))]
    atomic(out/"seal.json",info)
    atomic(out/"counts.json",rows)
    print(rows,flush=True)


def load(s,m):
    p=HERE/m/s
    r=json.loads((p/"seal.json").read_text())
    assert sha(p/"sensor.pt")==r["sensor"]
    return torch.load(p/"sensor.pt",weights_only=True,map_location="cuda"),r


def rows():
    return [r for m in MODES for s in SCENES for r in json.loads((HERE/m/s/"counts.json").read_text())]


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    if sys.argv[1:]:
        s,m=sys.argv[1:]
        assert s in SCENES and m in MODES
        build(s,m)
    else:
        verify_group(ROOT,"real_apertures",18)
        tasks={m+"_"+s:(set(),"v7_neighborhood",[s,m],
                [f"{STAGE}/{m}/{s}/"+v for v in ("counts.json","seal.json","sensor.pt")])
               for m in MODES for s in SCENES}
        run(STAGE,tasks,3)
        emit.save(STAGE,rows())
