"""Build registered, source-supported geometric rows on the existing TUM training inventory."""
from pathlib import Path
from hashlib import sha256
import time
import sys
import torch
import cv2
from experiments.v3ah_examples import (RUN,OUT as PRIOR,TRAIN,PER,IN,LABEL,load,submap,stored,
    read,publish,digest,material,tensor_id,signature)
from experiments.v3ah_fit import load_example
from experiments.v3au_inputs import OUT as RAYS,encoding,stem as rayfile
from splatgain.v3ah_choices import options
from splatgain.v3bl_contact import form,Contact,costs,commit

ROOT=RUN/"surface_response"
OUT=RUN/"results/v3bl"


def stamp():
    f=Path(__file__).resolve()
    return sha256((signature()+encoding()+digest(f)+digest(f.parents[1]/"src/splatgain/v3bl_contact.py")).encode()).hexdigest()


def stem(s,j):
    return ROOT/"training"/s/("%03d"%int(j))


def load_support(q):
    return Contact(**torch.load(stem(q["scene"],q["example"]).with_suffix(".pt"),
                  map_location="cpu",weights_only=True))


@torch.no_grad()
def build(s):
    assert s in TRAIN and not set(IN)&set(LABEL)
    parent=[q for q in read(PRIOR/"examples.csv") if q["scene"]==s]
    optical=[q for q in read(RAYS/"inputs.csv") if q["scene"]==s]
    code=stamp()
    bank,ref=load("smooth",s)
    for q,r in zip(parent,optical,strict=True):
        j=int(q["example"])
        assert r["parent"]==q["sha"] and ref["sensor"]==q["sensor"]
        rays=rayfile(s,j).with_suffix(".pt")
        assert digest(rays)==r["table"]
        path=stem(s,j)
        path.parent.mkdir(exist_ok=True,parents=True)
        if path.with_suffix(".csv").exists():
            continue
        before=time.monotonic()
        training=load_example(q)
        del training["target"]
        src,b,f=material(training,"cuda")
        samples=submap(bank,[int(q["first"])+i for i in IN])
        assert torch.equal(samples.T,src.data.T) and torch.equal(samples.K,src.data.K)
        c=form(samples,src,b)
        values,ok=options(b)
        empty=values[:1].expand(len(ok),-1)
        table,det,quad,log=costs(c,empty,values,partition=True)
        both=values[-1:].expand(len(ok),-1)
        x=commit(c,empty)
        y=commit(c,both)
        available=b.available.flatten()
        assert not c.precision[~available].count_nonzero()
        assert torch.isfinite(table).all() and det.min()>0. and torch.isfinite(y).all()
        assert tensor_id(f)==q["features"]
        file=path.with_suffix(".pt")
        stored(file,vars(c))
        record=dict(**q,source=q["sha"],code_bl=code,ray_table=r["table"],rows=digest(file),
             byte_rows=file.stat().st_size,old_contact=int((c.precision[0::2]>0.).sum()),
             new_contact=int((c.precision[1::2]>0.).sum()),prior_active=int(b.available[:,0].sum()),
             new_active=int(b.available[:,1].sum()),mean_weight=float(c.precision.mean()),
             determinant_min=float(det.min()),determinant_max=float(det.max()),
             largest=float(table.abs().max()),volume=float(log.abs().mean()),
             change=float((y-x).norm()),seconds=time.monotonic()-before)
        publish(path.parent,path.name,[record])
        if j%8==7:
            print(s,j+1,record["old_contact"],record["new_contact"],record["largest"],flush=True)


def seal():
    base=read(PRIOR/"examples.csv")
    known=stamp()
    result=[]
    for old in base:
        f=stem(old["scene"],old["example"])
        row,=read(f.with_suffix(".csv"))
        assert old.items()<=row.items() and row["code_bl"]==known
        assert digest(f.with_suffix(".pt"))==row["rows"]
        c=load_support(row).check()
        assert len(c.direction)==12*384 and c.direction.size(1)==66
        assert (float(row["determinant_min"])>0. and float(row["change"])>0.
                and int(row["old_contact"])<=int(row["prior_active"]) and int(row["new_contact"])<=int(row["new_active"]))
        result.append(row)
    assert len(result)==len(TRAIN)*PER==144
    OUT.mkdir(exist_ok=True,parents=True)
    publish(OUT,"examples",result)
    print("sealed",len(result),sum(int(r["old_contact"]) for r in result),
          sum(int(r["new_contact"]) for r in result),flush=True)


if __name__=="__main__":
    assert __debug__
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if sys.argv[1]=="seal":
        seal()
    else:
        torch.cuda.set_per_process_memory_fraction(.062)
        build(sys.argv[1])
