"""Repeat one failed residual test with a common immutable input to both forward passes."""
import json
import os
import struct
import sys
from unittest.mock import patch
import torch
from experiments.v4_queue import run,ROOT,atomic,sha
from experiments.v4_sources import read
from experiments.v4_controls import save
from experiments.v8_store import init,gpu,parts
from experiments.v8_grid import binary,constructor,bundle
from experiments.v8_real_grid import frames,reopen,grade,layers,estimate,op
from experiments.v8_direction_check import LIB
from splatgain.v8_direction import finish,native
from splatgain.v8_finish import sealed
from splatgain import v8_residual as layer
from splatgain.v8_stable import CheckedSolve

S,W="1_desk2",640
DEST=ROOT/"grid_balance"
ARMS=("raw","checked")
FILES=("base","odds","vector","mean","fit")


@torch.no_grad()
def build(publish=True):
    init()
    failed=[v for v in read(ROOT/"results/real_grid.csv") if v["arm"]=="odds"and float(v["equation"])>.001]
    assert len(failed)==1 and (failed[0]["scene"],int(failed[0]["width"]))==(S,W)
    t,c,z,k,src=frames(S,W)
    seed,t,identity=constructor(t,c,z,k,W,4,binary(W))
    assert identity==src["sensor"]
    values,_,packet,net=bundle(seed,t,c,z,k)
    old=reopen(S,W)
    base=values[0]
    pair=tuple(gpu(g)for g in parts(base))
    offset=int.from_bytes(base[:4],"little")+4
    histories=[]
    outputs=[]
    check=CheckedSolve()
    def render():
        result,_,_=net(pair,packet,chunk=32)
        a,b=(sealed(v,x.cpu().numpy())for v,x in zip((base[4:offset],base[offset:]),result,strict=True))
        return struct.pack("<I",len(a))+a+b
    for arm in ARMS:
        if arm=="raw":
            data=render()
            assert data==values[1]
        else:
            with patch.object(layer,"solve",check):
                data=render()
        error=net.summary()[:,0]
        if arm=="checked":
            assert check.calls==len(error)==2*len(packet["r"])
            assert torch.isfinite(error).all()and float(error.max())<=check.limit
        vector=finish(data,(t,c,z),k,native(LIB),3,batch=2)
        codes,_,_=estimate(layers(vector),t,c,z,k)
        out=dict(zip(FILES,(base,data,vector,op.encode(codes["mean"]),op.encode(codes["fit"])),strict=True))
        def different(other):
            return sum(int((x!=y).any(1).sum())for x,y in zip(parts(data),parts(other["odds"]),strict=True))
        metrics=dict(arm=arm,source_max=float(failed[0]["equation"]),input_same=int(old["base"]==base),
                     calls=len(error),over=int((error>check.limit).sum()),maximum=float(error.max()),
                     retried=check.retried,changed_vs_original=different(old),
                     changed_vs_raw=different(outputs[0]) if outputs else 0)
        outputs.append(out)
        histories.append(metrics)
        print(metrics,flush=True)
        if publish:
            folder=DEST/arm
            folder.mkdir(parents=True,exist_ok=False)
            record={}
            for name,x in out.items():
                p=folder/(name+".bin")
                with p.open("xb")as f:
                    f.write(x)
                assert x==p.read_bytes()
                record[name]=sha(p)
            atomic(folder/"record.json",record)
    assert histories[0]["over"]>0 and check.retried>0
    if publish:
        save("grid_balance",histories)
    return outputs


def score():
    rows=[]
    for i,arm in enumerate(ARMS):
        folder=DEST/arm
        stamps=json.loads((folder/"record.json").read_text())
        assert set(stamps)==set(FILES)
        items={}
        for key,h in stamps.items():
            p=folder/(key+".bin")
            assert sha(p)==h
            items[key]=p.read_bytes()
        if i==0:
            first=items["base"]
        else:
            assert items["base"]==first
        rows.extend(dict(trial=arm,**v)for v in grade(S,W,items))
    save("grid_balance_read",rows)


def queue():
    assert (ROOT/"receipts/real_grid.exit").read_text().strip()=="0"
    names=[f"grid_balance/{arm}/{k}"for arm in ARMS for k in ("record.json",*(a+".bin"for a in FILES))]
    jobs={"build":(set(),"v8_grid_balance",["build"],names+["results/grid_balance.csv"]),
          "read":({"build"},"v8_grid_balance",["read"],["results/grid_balance_read.csv"])}
    run("grid_balance",jobs,1)


if __name__=="__main__":
    os.umask(0o077)
    {() :queue, ("build",):build, ("read",):score}[tuple(sys.argv[1:])]()
