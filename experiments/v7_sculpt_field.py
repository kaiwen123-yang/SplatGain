"""Use the same post-quantization readers as the one- and two-fit controls."""
import os
import sys
import hashlib
import json
import time
import torch
from unittest.mock import patch
from experiments import v7_contour_field as earlier
from experiments.v7_moment_field import (sealed,setup,sensors,load,evidence,restore,packet,observation,augment,
       infer,ROOT,emit,run,read,sha,verify_group,run_panel,SCENES,VALID,OBJECTS,Collector,Seal,decode,encode)
from experiments.v7_sculpt_grid import STAGE,ARMS,BASES
from splatgain.v7_sculpt import requests,collect,estimate,apply,BLOCKS
from splatgain.v7_moments import change


def folder(s):
    assert s in OBJECTS
    return ROOT/STAGE/("direct"if s in SCENES else "inner")/"maps"/s


@torch.inference_mode()
def build(s):
    setup()
    torch.cuda.set_per_process_memory_fraction(.14)
    d,rgb,k,T,origin,base,candidate=sensors(s)
    ev=load(s)if s in SCENES else evidence(s)[0]
    out=Seal(STAGE,s,"direct")if s in SCENES else Collector(folder(s),s,hashlib.sha256(candidate).hexdigest())
    out.put("protected",base)
    options={name:sealed(s,"moment_field",name)for name in BASES}
    assert options["candidate"]==candidate
    net,h=restore("joint",11)
    b=augment(packet(s,"write"),observation(s,"real"))
    result=infer(net,b)
    p=d.new_full(d.shape,-1.)
    p.flatten(1).scatter_(1,b["px"].flatten(1).long(),result["layer"].softmax(-1)[...,1].flatten(1))
    del net,b,result
    measures={a:requests(ev,d,p,a)for a in ("strict","permissive","observed")}
    measures["free"]=requests(ev,d,anchor=0.)
    stats=[]
    for name,code in options.items():
        g=d.new_tensor(decode(code))
        out.put(name,code)
        begin=time.monotonic()
        def save(label,f):
            key=name+"_"+label
            raw=encode(f.cpu().numpy())
            out.put(key,raw)
            records=d.new_tensor(decode(raw))
            near=(records[:,10]<g[:,10])
            far=(records[:,10]>g[:,10])
            moved=(records[:,:3]!=g[:,:3]).any(-1)
            scaled=(records[:,7:10]!=g[:,7:10]).any(-1)
            stats.append(dict(scene=s,arm=key,source=name,sha=hashlib.sha256(raw).hexdigest(),
                 points=len(g),shift=int(moved.sum()),shape=int(scaled.sum()),lower=int(near.sum()),
                 raise_peak=int(far.sum()),changed=int((moved|scaled|near|far).sum()),
                 model=h if label.startswith("observed")else "none"))
        measure=measures["strict"]
        summary=collect(g,k,T,measure)
        first={}
        for mode in BLOCKS:
            step=estimate(summary,mode)
            first[mode]=apply(g,step)
            save(mode,first[mode])
            if mode=="joint":
                save("reverse",apply(g,step,reverse=True))
                save("shuffle",apply(g,step,shuffle=True))
        for key in ("free","permissive","observed"):
            first[key]=apply(g,estimate(collect(g,k,T,measures[key])))
            save(key,first[key])
        for mode in ("joint","peak","geometry","observed"):
            f=first[mode]
            measure=measures["observed"if mode=="observed"else "strict"]
            rule="joint"if mode=="observed"else mode
            for j in range(2,9):
                acc=collect(f,k,T,measure)
                f=apply(f,estimate(acc,rule),.80)
                if j==8 or (j in (2,4)and mode=="joint"):
                    save(mode+str(j),f)
                if mode=="joint"and j==8:
                    # The footprint correction may not expand atoms asked to expose a rear layer.
                    allowed=(torch.maximum(acc[:,35],summary[:,35])<=.015).float()
                    save("joint8_boost",change(f,allowed,2,"two"))
                    save("joint8_small",change(f,.35*allowed,2,"two"))
        print(s,name,len(g),round(time.monotonic()-begin,3),torch.cuda.max_memory_allocated(),flush=True)
    out.finish(ARMS)
    index={r["arm"]:r for r in stats}
    assert len(index)==len(ARMS)-4
    emit.save(STAGE+"_edits_"+s,[index[v]for v in ARMS[4:]])


def launch():
    verify_group(ROOT,"moment_field",16)
    tasks={"build_"+s:(set(),"v7_sculpt_field",["build",s],[str((folder(s)/"sealed.json").relative_to(ROOT)),
                      f"results/{STAGE}_edits_{s}.csv"])for s in OBJECTS}
    finished=set(tasks)
    for s in OBJECTS:
        item=f"{STAGE}/direct/results/panel_{s}.csv"if s in SCENES else f"results/{STAGE}_inner_{s}.csv"
        tasks["read_"+s]=(finished,"v7_sculpt_field",["score",s],[item])
    run(STAGE,tasks,2)
    for name,group in (("direct",SCENES),("inner",VALID)):
        records=[];fields=[]
        for s in group:
            path=folder(s)
            items=json.loads((path/"sealed.json").read_text())
            assert [t["arm"]for t in items]==list(ARMS)
            assert all(sha(path/(t["arm"]+".sgx"))==t["field"]for t in items)
            fields.extend(items)
            src=ROOT/STAGE/f"direct/results/panel_{s}.csv"if name=="direct"else ROOT/f"results/{STAGE}_inner_{s}.csv"
            records.extend(read(src))
        emit.save(f"{STAGE}_{name}",records)
        emit.save(f"{STAGE}_{name}_maps",fields)
    emit.save(STAGE+"_edits",[r for s in OBJECTS for r in read(ROOT/f"results/{STAGE}_edits_{s}.csv")])
    run_panel(STAGE,("direct",))


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    if len(sys.argv)==1:
        launch()
    else:
        action,s=sys.argv[1:]
        assert s in OBJECTS and action in ("build","score")
        if action=="build":
            build(s)
        else:
            with patch.multiple(earlier,STAGE=STAGE,ARMS=ARMS):
                earlier.evaluate(s)
