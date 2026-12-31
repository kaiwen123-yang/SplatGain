"""Freeze the paired geometry and its observation-only descriptors before creating training targets."""
import json
import os
import sys

import numpy as np
import torch

from experiments.v4_controls import save
from experiments.v4_queue import ROOT,atomic,sha,run
from experiments.v4_sources import read
from experiments.v5_packets import inputs
from experiments.v8_data import TRAIN,DIAGNOSTIC
from experiments.v8_store import V7,init,gpu,parts,reopen
from experiments.v8_condition_color import DEST
from experiments.v8_ray_compare import library
from experiments.v9_strips import CASES,writing,layers,sealed_field
from splatgain.v8_ray_depth import read as project,READS
from splatgain.v9_options import proposals,neighbours,statistics,HYP,CAP,DIM

FIT=TRAIN+DIAGNOSTIC
ALL=FIT+CASES
HOME=ROOT/"v9/options"
assert len(ALL)==len(set(ALL))==81


def parent(s):
    if s in FIT:
        (_,buf),=reopen(DEST/s,("base",))
        return tuple(gpu(g)for g in parts(buf))
    assert s in CASES
    return tuple(g for g,_ in layers(sealed_field(s)))


def stream(s):
    if s in CASES:
        return writing(s)
    assert s in FIT
    c,z,k,t,g=inputs(V7/"inputs"/s)
    assert len(t)==12 and z.shape==(12,480,640)
    group=np.arange(len(t))>=len(t)//2
    return gpu(t),k,gpu(z.astype("f")*.0002),gpu(c,torch.uint8),gpu(group,torch.long)


def render(pair,t,k,z,fn):
    K=gpu([[k[0],0.,k[2]+.5],[0.,k[1],k[3]+.5],[0.,0.,1.]])
    V=torch.linalg.inv(t)
    result=torch.empty_like(z)
    h,w=z.shape[1:]
    for i in range(0,len(t),4):
        view=V[i:i+4]
        fields=[project(g,view,K,h,w,fn)[0][...,READS.index("band_ray")]for g in pair]
        result[i:i+4]=torch.where(fields[1]>0.,fields[1],fields[0])
    assert torch.isfinite(result).all()
    return result


def record(file,data):
    assert not file.exists()
    with file.open("xb")as f:
        torch.save({k:v.cpu().contiguous()for k,v in data.items()},f)
    return sha(file)


def checked(s,key="input",device="cuda"):
    assert s in ALL and (key=="input"or key=="labels"and s in FIT)
    folder=HOME/s
    path=folder/(key+".pt")
    rec=json.loads((folder/(key+".json")).read_text())
    assert rec["signature"]==sha(path)
    state=torch.load(path,map_location=device,weights_only=True)
    assert len(next(iter(state.values())))==rec["options"]
    return state


@torch.inference_mode()
def features(pair,source):
    t,k,z,c,groups=source
    fn=library()
    bank,valid,owner,origin=proposals(*source)
    reference=render(pair,t,k,z,fn)
    neighbours_seen=neighbours(t,groups,owner,origin)
    assert not (neighbours_seen[:,:,None]==origin[:,None,:]).any()
    x,observed=statistics(bank,t,k,z,c,reference,neighbours_seen)
    assert x.shape==(len(bank),HYP,3,DIM)
    for y in (x,observed,bank):
        assert torch.isfinite(y).all()
    assert valid.any(1).all()and owner.bincount().max()<=CAP
    assert torch.equal(x[:,0,0,None].expand(-1,HYP,-1),x[:,:,0])
    return dict(x=x,obs=observed,valid=valid,owner=owner,bank=bank,origin=origin)


def prepare(s,publish=True):
    assert s in ALL
    init()
    source=stream(s)
    buf=features(parent(s),source)
    valid=buf["valid"]
    v=dict(scene=s,frames=len(source[0]),options=len(valid),old=int(valid[:,0].sum()),
           incoming=int(valid[:,1].sum()),matched=int(valid[:,2].sum()),groups=int(buf["owner"].unique().numel()),
           native_width=source[2].shape[-1],visible=int(((buf["obs"][...,1]>0)&valid[:,None]).sum()))
    assert v["old"]+v["incoming"]-v["matched"]==len(valid)
    if publish:
        folder=HOME/s
        folder.mkdir(exist_ok=False,parents=True)
        signature=record(folder/"input.pt",buf)
        atomic(folder/"input.json",dict(options=len(valid),signature=signature))
        save("v9_options_write_"+s,[v])
    print(v,flush=True)
    return buf


@torch.inference_mode()
def labels(s,preview=None):
    assert s in FIT
    init()
    publish=preview is None
    buf=checked(s)if publish else preview
    folder=V7/"inputs"/s
    targets=folder/"target.npz"
    assert sha(targets)==json.loads((folder/"seal.json").read_text())["files"][targets.name]
    with np.load(targets,allow_pickle=False)as f:
        t=gpu(f["T"])
        z=gpu(f["z"].astype("f")*.0002)
        c=gpu(f["rgb"],torch.uint8)
    assert len(t)==6
    k=(525.,525.,319.5,239.5)
    base=render(parent(s),t,k,z,library())
    ix=torch.arange(6,device=t.device)[None].expand(len(buf["valid"]),-1)
    _,stats=statistics(buf["bank"],t,k,z,c,base,ix)
    assert stats.shape==(len(ix),HYP,3,5)and torch.isfinite(stats).all()
    active=buf["valid"][:,None].expand(-1,HYP,-1)
    value=stats[...,0][active]
    row=dict(scene=s,options=len(ix),choices=len(value),visible=int((stats[...,1][active]>0).sum()),
             positive=int((value>0).sum()),negative=int((value<0).sum()),
             repaired=int(stats[...,2][active].sum()),damaged=int(stats[...,3][active].sum()))
    if publish:
        dest=HOME/s
        signature=record(dest/"labels.pt",dict(target=stats))
        atomic(dest/"labels.json",dict(options=len(ix),signature=signature))
        save("v9_options_label_"+s,[row])
    print(row,flush=True)
    return stats


def queue():
    assert (ROOT/"receipts/v9_peaks.exit").read_text().strip()=="0"
    jobs={s:(set(),"v9_options",["prepare",s],[f"v9/options/{s}/input.{ext}"for ext in ("pt","json")]+[
              f"results/v9_options_write_{s}.csv"])for s in ALL}
    deps=set(jobs)
    for s in FIT:
        jobs["label_"+s]=(deps,"v9_options",["label",s],[f"v9/options/{s}/labels.{ext}"for ext in ("pt","json")]+[
                    f"results/v9_options_label_{s}.csv"])
    run("v9_options",jobs,4)
    for mode,keys in (("write",ALL),("label",FIT)):
        save("v9_options_"+mode,[r for s in keys for r in read(ROOT/f"results/v9_options_{mode}_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)==1:
        queue()
    else:
        _,mode,name=sys.argv
        {"prepare":prepare,"label":labels}[mode](name)
