"""Only fold-level counts for the two observed trim comparator discrepancies."""
from collections import Counter
from itertools import islice
import json
import os
import sys

import torch

from experiments.v9_trim import (ROOT,run,read,save,init,gpu,decode,extra,sealed_field,reopen,library,
                                  kernel,OVERLAY,probes,geometry,LAYERS)
from experiments.v9_strips import layers,baseline
from experiments.v9_peaks import separate,rule

LAYER=LAYERS[1]
assert LAYER=="conditional_11"
AUDIT=(("lap1","reversed"),("lap3","symmetric"))


def tests(z,truth,valid):
    hit=valid&(z>0.)
    return hit&((z.double()-truth)<-.10),hit&(z.double()<truth-.10)


@torch.inference_mode()
def inspect(s,a):
    assert (s,a)in AUDIT
    init()
    fn,peak=library(),kernel(OVERLAY)
    raw=sealed_field(s)
    original=layers(raw)
    candidate=reopen(s,raw)[a]
    g=gpu(decode(extra(s,raw)[LAYER]))
    samples=iter(probes(s))
    totals={k:Counter()for k in ("plain",LAYER)}
    views=0
    while batch:=list(islice(samples,4)):
        ctx=geometry(batch)
        K,V,_,d,valid,_,_,lost=ctx
        old=baseline(original,ctx,fn)[0][...,1]
        new=baseline(candidate,ctx,fn)[0][...,1]
        out,_=separate(g,V,K[0],480,640,peak)
        out[lost]=0.
        start,prior=tests(old,d,valid)
        for mode,z in (("plain",new),(LAYER,rule(out,new,.70)[0])):
            front,other=tests(z,d,valid)
            delta=(front!=other)|(start!=prior)
            # No private images, locations, depths, identities or exact ray values leave the process.
            assert (((z.double()-d)+.10).abs()[front!=other]<2.e-15).all()
            assert (((old.double()-d)+.10).abs()[start!=prior]<2.e-15).all()
            totals[mode].update(dict(valid=valid.sum(),old=start.sum(),prior=prior.sum(),close=front.sum(),
                other=other.sum(),affected=delta.sum(),added=(front&~start).sum(),removed=(start&~front).sum(),
                earlier_add=(other&~prior).sum(),earlier_remove=(prior&~other).sum()))
        views+=len(batch)
    rows=[]
    source=read(ROOT/"results/v9_trim_read.csv")
    for m,vals in totals.items():
        r=dict(scene=s,arm=a,reader=m,views=views,**{k:int(t)for k,t in vals.items()})
        ref,=[x for x in source if x["scene"]==s and x["arm"]==a and x["reader"]==m]
        assert all(r[k]==int(ref[k])for k in ("views","valid","close"))
        assert r["earlier_add"]==int(ref["new_near"])and r["earlier_remove"]==int(ref["repaired_near"])
        assert r["close"]-r["old"]==r["added"]-r["removed"]
        rows.append(r)
    save("v9_trim_boundary_"+s,rows)


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)==1:
        assert not json.loads((ROOT/"receipts/v9_trim.json").read_text())["failed"]
        jobs={s:(set(),"v9_trim_boundary",[s,a],[f"results/v9_trim_boundary_{s}.csv"])for s,a in AUDIT}
        run("v9_trim_edges",jobs,2)
        save("v9_trim_boundary",[v for s,_ in AUDIT for v in read(ROOT/f"results/v9_trim_boundary_{s}.csv")])
    else:
        inspect(*sys.argv[1:])
