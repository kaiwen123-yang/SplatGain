"""Trace the single discrepancy between two ways of counting the 10 cm foreground transition."""
from collections import Counter
from itertools import islice
import json
import os
import sys

import torch
from experiments.v4_queue import ROOT,run
from experiments.v4_controls import save
from experiments.v4_sources import read
from experiments.v5_score import geometry
from experiments.v9_render import project,load,library,light
from experiments.v9_office_score import targets,artifacts,validate,OPEN,init

KEY=("3","noise",160)
COMMIT="38d9ecaf4cbdb8350e1ea572763fa5e75708ee0f"


@torch.inference_mode()
def audit():
    proof=validate(COMMIT)
    assert json.loads(OPEN.read_text())==proof
    init()
    _,stored,file,_=artifacts(KEY)
    fields=load({"base":stored["base"]},file)
    it=targets(KEY[0],proof)
    ray=library()
    totals=Counter()
    items=[]
    count=0
    while batch:=list(islice(it,4)):
        ctx=geometry(batch)
        k,V,_,truth,valid,_,_,_=ctx
        ids=light.angular(k[0],torch.linalg.inv(V)[:,:3,:3],480,640)
        depth={a:project(g,ctx,ray,ids)[0][...,1].double()for a,g in fields.items()}
        def masks(z):
            live=valid&(z>0.)
            diff=z-truth
            return live&(diff<-.10),live&(z<truth-.10),live&(diff.abs()<=.10)
        b,o,x=masks(depth["base"])
        q,p,y=masks(depth["go"])
        totals.update(dict(valid=valid.sum(),base_close=b.sum(),base_alt=o.sum(),close=q.sum(),alt=p.sum(),
                           base_ok=x.sum(),ok=y.sum(),alternate_add=(p&~o).sum(),alternate_remove=(o&~p).sum(),
                           direct_add=(q&~b).sum(),direct_remove=(b&~q).sum(),
                           base_disagree=(b!=o).sum(),go_disagree=(q!=p).sum()))
        changed=(b!=o)|(q!=p)
        for v,r,c in torch.nonzero(changed).tolist():
            obs=float(truth[v,r,c])
            old=float(depth["base"][v,r,c])
            new=float(depth["go"][v,r,c])
            items.append(dict(view=count+v,row=r,col=c,truth_hex=obs.hex(),base_hex=old.hex(),go_hex=new.hex(),
                              diff_hex=(new-obs).hex(),limit_hex=(obs-.10).hex()))
        count+=len(batch)
    row={k:int(v)for k,v in totals.items()}
    ref=[v for v in read(ROOT/"results/v9_office_read.csv")if v["path"]==KEY[0]and
         v["sensor"]==KEY[1]and int(v["width"])==KEY[2]and v["reader"]=="band_ray"]
    go,=[v for v in ref if v["arm"]=="go"]
    base,=[v for v in ref if v["arm"]=="base"]
    assert int(go["close"])==row["close"]and int(base["close"])==row["base_close"]
    assert int(go["ok10"])==row["ok"]and int(base["ok10"])==row["base_ok"]
    assert int(go["added_near"])==row["alternate_add"]and int(go["removed_near"])==row["alternate_remove"]
    assert row["direct_add"]-row["direct_remove"]==row["close"]-row["base_close"]
    assert len(items)>0 and row["valid"]==int(go["valid"])and count==int(go["views"])
    save("v9_office_boundary",[dict(path=KEY[0],sensor=KEY[1],width=KEY[2],views=count,**row)])
    save("v9_office_rounding",items)


if __name__=="__main__":
    os.umask(0o077)
    if not sys.argv[1:]:
        assert not json.loads((ROOT/"receipts/v9_office_score.json").read_text())["failed"]
        run("v9_office_boundary",{"audit":(set(),"v9_office_boundary",["audit"],
             ["results/v9_office_boundary.csv","results/v9_office_rounding.csv"])},1)
    elif sys.argv[1:]==["audit"]:
        audit()
    else:
        raise ValueError("unregistered argument")
