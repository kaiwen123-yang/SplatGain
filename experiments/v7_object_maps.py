"""Produce the prespecified map grid. This executable has no image-query path."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import torch
from experiments import v7_protocol as plan
from experiments.v7_interpret import load_object,update,predict
from experiments.v7_inner import Collector
from experiments.v7_scanbank import HERE,RELEASE,data,sealed
from experiments.v7_map import ROOT,run,atomic,sha,setup,emit
from experiments.v7_effects import model
from experiments.v5_summary import verify_group
from splatgain.v7_photomap import refine

STAGES=dict(plan.stages())
SPLITS={"validation":plan.PLACE,"evaluation":plan.HELD}
DEST=HERE/"registered"
assert plan.HELD==data.AVAILABLE and set(plan.PLACE)<=set(data.TRAIN)
FILES=("experiments/v7_protocol.py","experiments/v7_object_maps.py","experiments/v7_interpret.py",
       "experiments/v7_inner.py","experiments/v7_windows.py","experiments/v7_radiometry.py",
       "experiments/v7_scanbank.py","experiments/v7_sources.py","experiments/v7_owner.py",
       "experiments/v7_restoration.py","experiments/v7_competition.py",
       "src/splatgain/v7_ownership.py","src/splatgain/v7_competition.py","src/splatgain/v7_restoration.py",
       "src/splatgain/v7_subsets.py","src/splatgain/v7_factorial.py","src/splatgain/v7_direction.py",
       "src/splatgain/v7_stencil.py","src/splatgain/v7_stencil.cu","src/splatgain/v7_visits.py",
       "src/splatgain/v7_visits.cu","src/splatgain/v7_remedy.py","src/splatgain/v7_renew.py",
       "src/splatgain/v7_write.py","src/splatgain/v7_route.py","src/splatgain/v5_wire.py",
       "src/splatgain/v7_photomap.py","src/splatgain/v7_birth.py","src/splatgain/v7_refine_birth.cu")


def code():
    folder=Path(__file__).resolve().parents[1]
    values=[(p,sha(folder/p))for p in FILES]
    return hashlib.sha256(json.dumps(values,separators=(",",":")).encode("ascii")).hexdigest()


def group(split,stage):
    if split not in SPLITS or stage not in STAGES:
        raise ValueError("unregistered group")
    return "registered_"+split+"_"+stage.lower()


def manifest(s):
    path=HERE/"features"/s/"seal.json"
    m=json.loads(path.read_text())
    assert m["scene"]==s and m["model"]==RELEASE
    return m


def analytic(sources):
    terms,b,_=sources
    ref=terms[2]
    frames=len(terms[-1])
    # Empty per-pixel predictions make the analytical control independent of learned G/H/I parameters.
    return dict(stats=ref.new_zeros(frames,0,13),pose=ref.new_zeros(1,frames,6),
              match=torch.zeros(frames,0,device=ref.device,dtype=torch.bool),
              old=b["id"][0,:,:0].to(ref.device),px=b["px"][0,:,:0].to(ref.device))


def check_point(stage):
    if stage=="anchor":
        return {}
    family,j=stage.split("_")
    mod,_=model(family)
    assert tuple(mod.KINDS)+("local",)==plan.ACTORS[family]
    return {k:mod.verify(k,int(j))[0]["weights"]for k in plan.ACTORS[family]}


def now():
    torch.cuda.synchronize()
    return time.monotonic()


@torch.inference_mode()
def produce(s,split,stage):
    setup()
    torch.cuda.set_per_process_memory_fraction(.11)
    if s not in SPLITS[split]:
        raise ValueError("invalid map split")
    folder=DEST/split/stage/s
    source=manifest(s)
    if (folder/"index.json").exists():
        validate(s,split,stage,check_point(stage))
        return
    sources=load_object(s)
    terms,pack,agreement=sources
    raw,g,f,ev,rgb,d,k,T=terms
    collector=Collector(folder,s,sha(sealed(s,"field.pt")))
    timing=[]
    if stage=="anchor":
        collector.put("protected",raw)
        collector.put("candidate",sealed(s,"candidate.sgx").read_bytes())
        for tag,use in (("analytic",False),("analytic_direction",True)):
            begin=now()
            field,count=update(sources,analytic(sources),variant="analytic",directional=use,
                               adaptive=False,mode="landmark"if use else "none")
            collector.put(tag,field,"none",count,now()-begin)
    else:
        family,j=stage.split("_")
        mod,_=model(family)
        for actor in plan.ACTORS[family]:
            before=now()
            params=mod.restore(actor,int(j))
            loading=now()-before
            memo={}
            live=None
            for variant in plan.policies(family,actor):
                if variant.forward=="live"and live is not None:
                    r,digest=live
                    elapsed=memo["live"]
                else:
                    begin=now()
                    r,digest=predict(sources,family,actor,int(j),variant=variant.forward,params=params)
                    elapsed=now()-begin
                    if variant.forward=="live":
                        live=(r,digest)
                        memo["live"]=elapsed
                start=now()
                field,count=update(sources,r,**variant.options())
                born=added=0
                if variant.supplement:
                    prev=len(field)
                    (step,field,born),=refine(field,r,ev,rgb,d,k,T,variant.supplement,steps=(4,))
                    assert step==4
                    added=len(field)-prev
                duration=now()-start
                name=stage+"_"+actor+"_"+variant.name
                collector.put(name,field,digest,count,duration)
                timing.append(dict(scene=s,arm=name,load_s=loading,infer_s=elapsed,update_s=duration,
                      birth=born,extra=added,peak_bytes=torch.cuda.max_memory_allocated()))
                del r,field
            del params,live
    collector.finish(STAGES[stage])
    atomic(folder/"timing.json",timing)
    index=dict(scene=s,stage=stage,split=split,input=source["source"],source=source["files"]["field.pt"],
              start=source["files"]["protected.sgx"],implementation=code(),maps=sha(folder/"sealed.json"),
              timing=sha(folder/"timing.json"))
    atomic(folder/"index.json",index)


def validate(s,split,stage,weights):
    assert s in SPLITS[split]
    folder=DEST/split/stage/s
    meta=manifest(s)
    idx=json.loads((folder/"index.json").read_text())
    assert idx==dict(scene=s,stage=stage,split=split,input=meta["source"],source=meta["files"]["field.pt"],
              start=meta["files"]["protected.sgx"],implementation=code(),maps=sha(folder/"sealed.json"),
              timing=sha(folder/"timing.json"))
    records=json.loads((folder/"sealed.json").read_text())
    runtime=json.loads((folder/"timing.json").read_text())
    assert tuple(r["arm"]for r in records)==STAGES[stage]
    assert not runtime if stage=="anchor"else tuple(r["arm"] for r in runtime)==STAGES[stage]
    for r in records:
        a=r["arm"]
        expected="none"if stage=="anchor"else weights[a.split("_")[2]]
        assert r["scene"]==s and r["model"]==expected and r["source"]==idx["source"]
        if a in ("protected","candidate"):
            assert r["field"]==meta["files"][a+".sgx"]
        file=folder/(a+".sgx")
        assert sha(file)==r["field"]and r["size"]==file.stat().st_size==72+r["points"]*20
        assert 0<=r["shrunk"]<=r["possible"]<=r["opening"]
    for item in runtime:
        assert 0<=item["extra"]<=item["birth"]and min(item[k]for k in ("load_s","infer_s","update_s","peak_bytes"))>0
    return idx,records,runtime


def queue(split,stage,workers):
    name=group(split,stage)
    verify_group(ROOT,"radiometry",4)
    weights=check_point(stage)
    jobs={s:(set(),"v7_object_maps",[split,stage,s],[f"object_study/registered/{split}/{stage}/{s}/"+p
                for p in ("index.json","sealed.json","timing.json")])for s in SPLITS[split]}
    run(name,jobs,workers)
    data=[validate(s,split,stage,weights)[0]for s in SPLITS[split]]
    emit.save(name,data)


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)==4:
        split,stage,s=sys.argv[1:]
        produce(s,split,stage)
    else:
        split,stage=sys.argv[1:]
        queue(split,stage,int(os.environ.get("SG_OBJECT_WORKERS","2")))
