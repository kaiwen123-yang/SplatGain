"""Paired fixed-direction tests and object-specific precision at frozen reference pixels."""
import json
import sys
import os
import torch
import numpy as np
from experiments.v4_controls import save
from experiments.v4_queue import ROOT,run,sha
from experiments.v4_sources import read,preload
from experiments.v7_trace import SCENES,TOTAL,test,frames,V6
from experiments.v5_recheck import reference
from splatgain.v5_wire import decode
from splatgain.v3x_compact import unpack
from splatgain.v3z_edges import valid


def registered(s,stage,m):
    root=V6 if stage=="previous" else ROOT
    name="pair"if stage=="previous"else stage
    d=root/name/m/"maps"/s
    records=json.loads((d/"sealed.json").read_text())
    for q in records:
        a=q["arm"]
        if stage=="previous"and a not in ("aligned_11","aligned_29","aligned_47"):
            continue
        p=d/(a+".sgx")
        assert sha(p)==q["field"]
        yield a,decode(p.read_bytes())


def measurements(img,ix,ref):
    z=img.ravel()[ix].astype("d")
    band,shape=test(z,ref)
    correct=valid(z)&(abs(z-ref)<=.1)
    front=(z<ref-.1)&valid(z)
    gap=np.minimum(z[:,0],z[:,2])-z[:,1]
    return dict(n=len(ref),center=correct[:,1].sum(),sides=correct[:,[0,2]].all(1).sum(),
        depth=band.sum(),shape=shape.sum(),blocked=front[:,[0,2]].sum(),
        missing=(~valid(z)).sum(),gap=((gap>.1000001)&valid(z).all(1)).sum(),
        depth2=(valid(z)&(abs(z-ref)<=.02)).all(1).sum())


@torch.inference_mode()
def assay(s,m,stage):
    from experiments.eth_maps import draw,planes
    import cv2
    torch.set_num_threads(1)
    preload()
    torch.cuda.set_per_process_memory_fraction(.12)
    probes=frames(s)
    rows=[]
    def process(name,g):
        cloud=planes(torch.tensor(g,device="cuda"))
        acc={}
        for i,q,_,ctx,sensor,obj,_ in probes:
            rgb,img=draw(cloud,q.pose,q.K,q.depth.shape)
            for r in TOTAL:
                f=ROOT/"trace"/s/f"{i}_{r}.npz"
                if f.exists():
                    with np.load(f)as t:
                        item=measurements(img,t["ix"],t["ref"])
                    for key,value in item.items():
                        tag=f"r{r}_{key}"
                        acc[tag]=acc.get(tag,0)+int(value)
            mask=valid(q.depth)
            good=(img>0)&(abs(img.astype("d")-q.depth)<=.10)
            ring=(cv2.dilate(obj.astype("u1"),np.ones((7,7),"u1"))>0)&~obj
            for k,region in (("object",obj),("ring",ring)):
                selected=region&mask
                for metric,flag in (("n",selected),("ok",good),("missing",img<=0),
                               ("close",(img>0)&(img<q.depth-.1))):
                    tag=k+"_"+metric
                    acc[tag]=acc.get(tag,0)+int((flag&selected).sum())
        for r in TOTAL:
            for key in ("n","center","sides","depth","shape","blocked","missing","gap","depth2"):
                acc.setdefault(f"r{r}_{key}",0)
        rows.append(dict(scene=s,arm=name,**dict(sorted(acc.items()))))
    process("compact",unpack(reference(s,m).read_bytes()))
    for a,g in registered(s,"previous",m):
        process("v6_"+a,g)
    for a,g in registered(s,stage,m):
        process(a,g)
    save(f"assay_{stage}_{m}_{s}",rows)


def run_panel(stage,modes):
    jobs={}
    for s in SCENES:
        for m in modes:
            key=f"{m}_{s}"
            jobs[key]=(set(),"v7_assay",[stage,m,s],[f"results/assay_{stage}_{key}.csv"])
    run("assay_"+stage,jobs,4)
    out=[]
    for m in modes:
        table=[a for s in SCENES for a in read(ROOT/"results"/f"assay_{stage}_{m}_{s}.csv")]
        for a in set(x["arm"] for x in table):
            series=[x for x in table if x["arm"]==a]
            assert len(series)==len(SCENES)
            for r,n in TOTAL.items():
                assert sum(int(x[f"r{r}_n"]) for x in series)==n
        out.extend([dict(mode=m,**a)for a in table])
    save("assay_"+stage,out)


if __name__=="__main__":
    os.umask(0o077)
    stage=sys.argv[1]
    assert stage.isidentifier()
    if len(sys.argv)==4:
        assay(sys.argv[3],sys.argv[2],stage)
    else:
        book=json.loads((ROOT/"receipts"/(stage+".json")).read_text())
        assert book["done"]and not book["failed"]
        run_panel(stage,("direct","prior") if (ROOT/stage/"prior").exists()else ("direct",))
