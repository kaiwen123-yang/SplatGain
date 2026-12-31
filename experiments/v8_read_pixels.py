"""Attribute an integer image mismatch between a batched and a single-view renderer."""
from collections import Counter
from itertools import islice
import os
import sys
from unittest.mock import patch

import torch

from experiments import v8_radiance
from experiments.v4_queue import ROOT,run
from experiments.v4_controls import save
from experiments.v4_sources import TUM,read
from experiments.v5_score import geometry,probes
from experiments.v8_store import init
from experiments.v8_color_surface import field
from splatgain.v8_radiance import appearance


def serial(g,q,c,mode):
    return torch.cat([appearance(g,q,x[None],mode)for x in c],0)


@torch.inference_mode()
def inspect(s,limit=None):
    init()
    entries={str(j):field(s,"odds",str(j)) for j in range(8)}
    single={v["rep"]:v for v in read(ROOT/"results/read_verified_vector.csv")if v["scene"]==s}
    data={j:Counter()for j in entries}
    samples=islice(probes(s),limit)
    while batch:=list(islice(samples,4)):
        k,v,c,d,valid,_,_,lost=geometry(batch)
        cb=torch.linalg.inv(v)[:,:3,3]
        cs=torch.cat([torch.linalg.inv(x[None])[:,:3,3]for x in v],0)
        for j,(pair,q) in entries.items():
            def paint(V,centre,absent):
                z,p=v8_radiance.draw(pair,V,k[0],480,640,absent,centre=centre)
                return z,(255.*p).clamp(0.,255.).byte()
            def one(centre):
                vals=[paint(v[i:i+1],centre[i:i+1],lost[i:i+1])for i in range(len(v))]
                return tuple(torch.cat(seq)for seq in zip(*vals,strict=True))
            z,x=paint(v,cb,lost)
            zs,y=one(cs)
            zz,u=paint(v,cs,lost)
            with patch.object(v8_radiance,"appearance",serial):
                zr,r=paint(v,cs,lost)
            assert torch.equal(z,zs)and torch.equal(z,zz)and torch.equal(z,zr)
            delta=(x.int()-y.int()).abs()
            rec=data[j]
            rec.update(dict(views=len(v),channels=c.numel(),centres=(cb!=cs).any(1).sum(),
                      pixels=(delta>0).any(-1).sum(),different=(delta>0).sum(),absolute=delta.sum(),
                      centre_only=(x!=u).sum(),after_centre=(u!=y).sum(),serial_colour=(u!=r).sum(),
                      after_serial=(r!=y).sum(),sse_batch=(x.int()-c).square().sum(),
                      sse_single=(y.int()-c).square().sum()))
            rec["worst"]=max(int(rec["worst"]),int(delta.max()))
    rows=[]
    for j,(g,q)in entries.items():
        item=dict(scene=s,rep=j,**{k:int(v)for k,v in data[j].items()})
        if limit is None:
            assert item["views"]==int(q["views"])==int(single[j]["views"])
            assert item["sse_batch"]==int(q["sse"])
            assert item["sse_single"]==int(single[j]["sse"])
        rows.append(item)
    return rows


def queue():
    assert (ROOT/"receipts/read_resume.exit").read_text().strip()=="0"
    jobs={s:(set(),"v8_read_pixels",[s],[f"results/read_pixels_{s}.csv"])for s in TUM}
    run("read_pixels",jobs,2)
    save("read_pixels",[r for s in TUM for r in read(ROOT/f"results/read_pixels_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if not sys.argv[1:]:
        queue()
    else:
        _,s=sys.argv
        assert s in TUM
        save("read_pixels_"+s,inspect(s))
