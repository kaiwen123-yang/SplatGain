"""Learn an action's value on six other cameras, using the internal 24-object group exclusively."""
import os
import sys
import json
from functools import lru_cache
import numpy as np
import torch
from experiments.v7_map import ROOT,setup,run,emit,sha,atomic
from experiments.v7_factorial import packet
from experiments.v7_windows import files,modify,dump,split,DEST as WINDOWS
from experiments.v7_scanbank import data,HERE,STORE,sealed,source
from experiments.v7_owner import TRAIN,VALID
from experiments.v7_inner import query_stream
from experiments.v5_summary import verify_group
from splatgain.v7_effectbank import bank,measure,target,normalized,encoded,TYPES

VARIANTS=("real","mixed")
SUBJECTS=(*TRAIN,*VALID)
SAMPLES=tuple((s,v)for s in SUBJECTS for v in VARIANTS)
DEST=HERE/"other_view"
assert len(SAMPLES)==48 and not set(SUBJECTS)&set(data.HELD)


def context(s,v):
    if (s,v)not in SAMPLES:
        raise ValueError("training and calibration only")
    c,z,k,T,_=source(s)
    g=torch.load(sealed(s,"field.pt"),map_location="cuda",weights_only=True)
    U,f,_=modify(s,v,T,g)
    d=torch.tensor(z.astype("f")/5000.,device="cuda")
    rgb=torch.tensor(c,device="cuda").contiguous()
    pack,truth=files(s,v,False)
    assert truth is None
    b={key:packet(pack,key)for key in ("id","px","match","available","proposal","measured")}
    return bank(f,b,rgb,U,k),rgb,d,k,U,pack


def observation(options,rgb,d,k,T):
    n=len(T)
    assert n>=7 and d.size(0)==n
    segments=(slice(0,n//2),slice(n//2,n))
    quantities=[]
    for part in segments:
        q=measure(options,k,T[part],d[part],rgb[part],begin=part.start)
        quantities.append(normalized(q))
    desc=torch.cat([*quantities,options["mask"][...,None].float()],-1)
    return dict(consequence=desc,allowed=options["mask"])


def teacher(s,options,k):
    if s not in SUBJECTS:
        raise ValueError("no external queries")
    m=json.loads((STORE/s/"manifest.json").read_text())
    data.validate(s,m)
    assert m["split"]=="train"and s not in data.HELD
    frames=list(query_stream(m))
    assert len(frames)==6
    T=np.stack([v[0]for v in frames])
    rgb=torch.tensor(np.stack([v[1]for v in frames]),device="cuda").contiguous()
    d=torch.tensor(np.stack([v[2]for v in frames]),device="cuda",dtype=torch.float32)
    assert all(np.allclose(k,t[3].ravel()[[0,4,2,5]])for t in frames)
    observed=measure(options,k,T,d,rgb,independent=True)
    return target(observed)


@torch.inference_mode()
def generate(s,v):
    setup()
    torch.cuda.set_per_process_memory_fraction(.087)
    options,rgb,d,k,T,pack=context(s,v)
    folder=DEST/s/v
    folder.mkdir(exist_ok=True,parents=True)
    # First seal the complete forward features. Later targets never overwrite this path.
    desc=observation(options,rgb,d,k,T)
    forward=dump(folder/"write.pt",split(desc))
    original=sha(WINDOWS/s/v/"observed.pt")
    record=dict(scene=s,variant=v,split="fit"if s in TRAIN else "validation",source=original,
                observed=forward,atoms=options["n"],offers=len(options["field"])-options["n"])
    atomic(folder/"write.json",record)
    responses=teacher(s,options,k)
    gain,risk,impact=responses[...,:3].unbind(-1)
    totals=[]
    for j,kind in enumerate(TYPES):
        ok=desc["allowed"][...,j]
        present=ok&(impact[...,j]>.005)
        increases=present&(gain[...,j]-risk[...,j]>.025)
        hurts=present&(risk[...,j]-gain[...,j]>.025)
        totals.append(dict(kind=kind,admitted=int(ok.sum()),overlap=int(present.sum()),
                          improved=int(increases.sum()),harmed=int(hurts.sum())))
    labels=dump(folder/"supervision.pt",split(dict(unseen=encoded(responses))))
    assert sha(folder/"write.pt")==forward
    atomic(folder/"seal.json",dict(**record,supervision=labels,counts=totals,peak=torch.cuda.max_memory_allocated()))
    print(s,v,record["offers"],totals,torch.cuda.max_memory_allocated())


@lru_cache(maxsize=96)
def tensors(s,v,supervision=False):
    if (s,v)not in SAMPLES:
        raise ValueError("external subjects cannot enter this experiment")
    p=DEST/s/v
    base=json.loads((p/"write.json").read_text())
    assert base["source"]==json.loads((WINDOWS/s/v/"seal.json").read_text())["observed"]
    if supervision:
        file=p/"supervision.pt"
        assert sha(file)==json.loads((p/"seal.json").read_text())["supervision"]
    else:
        file=p/"write.pt"
        assert sha(file)==base["observed"]
    values=torch.load(file,weights_only=True,mmap=True,map_location="cpu")
    assert set(values)==({"unseen"}if supervision else {"consequence","allowed"})
    return values


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    if len(sys.argv)>1:
        for s,v in SAMPLES[int(sys.argv[1])::6]:
            generate(s,v)
    else:
        verify_group(ROOT,"interventions",6)
        jobs={str(j):(set(),"v7_future",[str(j)],[f"object_study/other_view/{s}/{v}/"+q
               for s,v in SAMPLES[j::6]for q in ("seal.json","write.json")])for j in range(6)}
        run("other_view",jobs,2)
        rows=[]
        for s,v in SAMPLES:
            rec=json.loads((DEST/s/v/"seal.json").read_text())
            values=rec.pop("counts")
            rows.extend(dict(**rec,**q)for q in values)
        emit.save("other_view",rows)
