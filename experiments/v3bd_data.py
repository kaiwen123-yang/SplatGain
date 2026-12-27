"""Build disjoint target-row camera equations on the exact stored training candidates."""
from hashlib import sha256
from pathlib import Path
import sys
import cv2
import numpy as np
import torch

from experiments.v3ah_examples import (RUN,OUT as PREV,TRAIN,PER,IN,LABEL,LIB,signature as earlier,
    read,publish,digest,stored,load,submap,tensor_id,example)
from experiments.v3ah_fit import load_example
from experiments.v3ae_scene import Source,proposals,normals
from splatgain.v3ae_factors import accumulate,assemble
from splatgain.v3ah_choices import Board,options
from splatgain.v3bd_predict import split,build,choose,local,Envelope

ROOT=RUN/"forecast"
OUT=RUN/"results/v3bd"


def signature():
    src=Path(__file__).resolve()
    model=src.parents[1]/"src/splatgain/v3bd_predict.py"
    return sha256((digest(src)+digest(model)+digest(LIB)+earlier()).encode()).hexdigest()


def form(data,original=None,pattern="interleaved"):
    if original is None:
        cloud,owner,old=proposals(data)
        direction=torch.from_numpy(normals(cloud.cpu().numpy())).to(cloud.device)
    else:
        assert all(torch.equal(getattr(data,k).cpu(),original[k]) for k in ("K","T"))
        cloud=original["field"].to(data.T.device)
        owner=original["owner"].to(data.T.device)
        direction=original["direction"].to(data.T.device)
        old=int(original["old"])
    def raw(t):
        return t.detach().cpu().numpy()
    g=np.concatenate([raw(cloud[:,:3]),raw(direction),raw(cloud[:,7:8]),raw(cloud[:,10:])],1)
    pair,terms,estimate=accumulate(LIB,g,raw(owner),raw(data.T),raw(data.K),
                    raw(data.rgb).reshape(-1,120,160,3),raw(data.depth).reshape(-1,120,160))
    pair=torch.from_numpy(pair).to(cloud.device)
    terms=torch.from_numpy(terms).to(cloud.device)
    n=len(pair)
    indices=torch.arange(n,device=cloud.device)
    if pattern=="interleaved":
        mask=indices%2==0
    elif pattern=="block":
        mask=indices%4<2
    else:
        raise ValueError("invalid partition")
    whole,a,b=split(pair,terms,mask)
    factors=assemble(pair,terms)
    del pair,terms
    src=Source(cloud,direction,owner,data,factors,torch.from_numpy(estimate).to(cloud.device),old)
    transfer=build(a,b)
    item=example(data,source=src) if original is None else original
    board=Board(**item["board"]).to(cloud.device)
    assert torch.equal(board.available.flatten(),torch.bincount(owner,minlength=board.available.numel())>0)
    # The analytic split and old example can differ slightly because the original
    # atomic additions were made in another process. Keep both identities explicit.
    err=float(((board.diag-transfer.diag).abs()/(1.+board.diag)).max())
    if err>.001:
        raise ValueError("fold base is inconsistent with the sealed input")
    assert torch.allclose(whole.D.view_as(board.diag),transfer.diag,rtol=1.e-5,atol=1.e-5)
    return src,board,item["features"].to(cloud.device),transfer,err


def stem(s,j):
    return ROOT/"inputs"/s/("%03d"%int(j))


@torch.no_grad()
def training(s):
    assert not set(IN)&set(LABEL) and s in TRAIN
    base,meta=load("smooth",s)
    group=[r for r in read(PREV/"examples.csv") if r["scene"]==s]
    code=signature()
    assert len(group)==PER
    for row in group:
        j=int(row["example"])
        d=stem(s,j)
        d.parent.mkdir(exist_ok=True,parents=True)
        if d.with_suffix(".csv").exists():
            continue
        original=load_example(row)
        # The teacher measurements are unused for every camera split.
        del original["target"]
        frames=[int(row["first"])+i for i in IN]
        assert meta["sensor"]==row["sensor"]
        src,board,f,b,err=form(submap(base,frames),original)
        assert row["addresses"]==tensor_id(src.owner) and row["features"]==tensor_id(f)
        values,_=options(board)
        pose,action,t=choose(board,b,"adaptive")
        _,u,_=choose(board,b,"zero")
        logits,level=local(b,action,values)
        assert torch.isfinite(logits).all() and torch.isfinite(pose).all()
        file=d.with_suffix(".pt")
        stored(file,b.dump())
        rec=dict(**row,parent=row["sha"],operator=code,split=digest(file),file_bytes=file.stat().st_size,
              error=err,selected=float(t),strength_min=float(level.min()),strength_max=float(level.max()),
              altered=int((u!=action).any(1).sum()),all_actions=tensor_id(action))
        publish(d.parent,d.name,[rec])
        if j%6==5:
            print(s,j+1,rec["selected"],rec["altered"],flush=True)


def verify():
    reference=read(PREV/"examples.csv")
    code=signature()
    records=[]
    for r in reference:
        p=stem(r["scene"],r["example"])
        row,=read(p.with_suffix(".csv"))
        assert row.items()>=r.items() and row["operator"]==code
        assert digest(p.with_suffix(".pt"))==row["split"] and 0.<=float(row["selected"])<=1.
        records.append(row)
    assert len(records)==144
    OUT.mkdir(exist_ok=True,parents=True)
    publish(OUT,"examples",records)
    print(len(records),"calibrated",np.mean([float(q["selected"]) for q in records]),
          sum(int(q["altered"]) for q in records),flush=True)


if __name__=="__main__":
    assert __debug__
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if sys.argv[1]=="verify":
        verify()
    else:
        torch.cuda.set_per_process_memory_fraction(.066)
        training(sys.argv[1])
