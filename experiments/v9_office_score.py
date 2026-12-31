"""One registered opening, two readers, no changes to any of the office models."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import islice
import json
import os

import cv2
import numpy as np
import torch

from experiments.v4_queue import ROOT,run
from experiments.v4_sources import read
from experiments.v4_controls import save
from experiments.v5_score import geometry
from experiments.v8_store import init,gpu
from experiments.v8_grade import join
from experiments.v8_radiance import projected
from experiments.v8_ray_compare import library,frozen_output,counts,READS
from experiments.v9_office_input import K,slots,poses
from experiments.v9_office_seal import (validate,authorize,verify,artifacts,OPEN,OFFICE,SPLITS,FULL,tag)
from experiments.v9_render import measure,load,image_score,formatted
from experiments.v9_partition_maps import sample,kernel,LIB
from splatgain.v5_wire import decode
from splatgain.v3af_shape import triples
from splatgain import v8_unranged as background


def targets(j,proof):
    from experiments.eth_maps import measured
    if not OPEN.is_file()or json.loads(OPEN.read_text())!=proof:
        raise ValueError("the registered opening has not passed")
    verify("clean"+j,"sealed")
    sensor=np.array([[K[0],0.,K[2]],[0.,K[1],K[3]],[0.,0.,1.]])
    t=poses(j)
    refs=slots(j)[1]
    digest=sha256(np.stack([t[i]for i in refs]).astype("<f8").tobytes()).hexdigest()
    signed=[v for v in read(ROOT/"results/v9_office_cameras.csv")if v["scene"].startswith(j+"_")]
    assert len(signed)==4 and all(r["query_pose"]==digest for r in signed)
    folder=OFFICE/("clean"+j)/"sealed"
    for i in refs:
        assert i not in slots(j)[0]
        c=cv2.imread(str(folder/"rgb"/f"{i}.png"),cv2.IMREAD_UNCHANGED)
        z=cv2.imread(str(folder/"depth"/f"{i}.png"),cv2.IMREAD_UNCHANGED)
        if c.shape!=(480,640,3)or c.dtype!=np.uint8 or z.shape!=(480,640)or z.dtype!=np.uint16:
            raise ValueError("inconsistent query camera")
        rgb=np.ascontiguousarray(c[::-1,:,::-1])
        depth=np.ascontiguousarray(z[::-1])
        d=depth.astype("d")/5000.
        yield t[i],rgb,d,sensor,measured(depth),{r:triples(d,r)for r in (3,7)},None


@torch.inference_mode()
def additions(raw,extra,stream,identity):
    from experiments.v3o_controls import metric
    cnn=metric()
    model=load({"mass":raw})["mass"]
    cloud,pair,table=model
    ray=library()
    fn=kernel(LIB)
    unique={}
    ids={}
    for name,buf in extra.items():
        key=sha256(buf).hexdigest()
        if key not in unique:
            unique[key]=gpu(decode(buf))
        ids[name]=key
    masks={}
    colors={}
    frames=0
    while batch:=list(islice(stream,4)):
        ctx=geometry(batch)
        k,V,c,d,valid,_,_,lost=ctx
        assert not lost.any()
        truth=c.float().permute(0,3,1,2).contiguous()
        z,_,_=frozen_output(cloud,ctx,ray)
        left,right=projected(pair,V,k[0],480,640,lost)
        original,colour=join(left,right,"mix_rgb")
        assert torch.equal(original,z[...,0].double())
        directions=background.angular(k[0],torch.linalg.inv(V)[:,:3,:3],480,640)
        pic=background.apply(colour,background.mass(left,right),directions,table)
        base=z[...,READS.index("band_ray")]
        prior=valid&(base>0.)&(base.double()<d-.10)
        for key,g in unique.items():
            for mode,estimate,rgb in sample(g,ctx,base,pic,fn):
                _,q=counts(torch.stack([base,estimate],-1),ctx)
                near=valid&(estimate>0.)&(estimate.double()<d-.10)
                q.update(new_near=(near&~prior).sum(),repaired_near=(prior&~near).sum(),
                         changed=(valid&(estimate!=base)).sum())
                masks.setdefault((key,mode),Counter()).update(q)
                color=(255.*rgb).clamp(0.,255.).byte()
                colors.setdefault((key,mode),Counter()).update(image_score(truth,color,valid,cnn))
        frames+=len(batch)
    output=[]
    for a,key in ids.items():
        for reader in ("core","tight"):
            output+=formatted({(a,reader):masks[key,reader]},{a:colors[key,reader]},frames,identity)
    return output


def score(commit,args,section):
    init()
    proof=validate(commit)
    assert json.loads(OPEN.read_text())==proof
    assert args in (FULL if section=="extra"else SPLITS)
    j,m,w=args
    name=tag(*args)
    entries,stored,path,extra=artifacts(args)
    rows=[q for q in read(ROOT/"results/v9_office_seal.csv")if q["scene"]==name]
    assert [{k:str(v)for k,v in item.items()}for item in entries]==rows
    data=dict(path=j,sensor=m,width=w)
    stream=targets(j,proof)
    if section=="extra":
        out=additions(stored["mass"],extra,stream,data)
        reference=read(ROOT/f"results/v9_office_read_{name}.csv")
        anchor,=[v for v in reference if v["arm"]=="mass" and v["reader"]=="band_ray"]
        for row in out:
            if row["arm"]=="empty":
                assert all(int(anchor[k])==row[k]for k in ("ok2","ok10","close","distant","r3_hit",
                              "r7_hit","views","valid","sse","valid_sse"))
        label="effect"
    else:
        out=measure(load(stored,path),stream,data)
        label="read"
    assert all(q["views"]==len(slots(j)[1])for q in out)
    save("v9_office_"+label+"_"+name,out)


def queue(commit):
    assert (ROOT/"receipts/v9_office_seal.exit").read_text().strip()=="0"
    jobs={"open":(set(),"v9_office_score",["--open",commit,"--task","open"],["v9/office/opening.json"])}
    for section,records in (("main",SPLITS),("extra",FULL)):
        for args in records:
            key=tag(*args)
            head="effect"if section=="extra"else"read"
            deps={"open"}if section=="main"else{"open","main_"+key}
            jobs[section+"_"+key]=(deps,"v9_office_score",["--open",commit,"--task",section,"--set",key],
                                    [f"results/v9_office_{head}_{key}.csv"])
    run("v9_office_score",jobs,4)
    for table,sets in (("read",SPLITS),("effect",FULL)):
        save("v9_office_"+table,[v for args in sets for v in read(ROOT/f"results/v9_office_{table}_{tag(*args)}.csv")])


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument("--open",required=True,help="full committed and verified GitHub receipt revision")
    p.add_argument("--task",choices=("open","main","extra"))
    p.add_argument("--set")
    a=p.parse_args()
    if not a.task:
        queue(a.open)
    elif a.task=="open":
        authorize(a.open)
    else:
        config,=[v for v in SPLITS if tag(*v)==a.set]
        score(a.open,config,a.task)
