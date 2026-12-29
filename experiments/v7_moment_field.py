"""One-map optical correction at constant point count, plus co-located replicas and a two-fit control."""
import sys
import os
import torch
import json
import hashlib
from unittest.mock import patch
from experiments.v7_contour_field import (readout,sensors,SCENES,VALID,OBJECTS,packet,load,evidence,Collector,
        restore,augment,observation,infer,ROOT,setup,emit,run,sha,read,Seal,verify_group,run_panel,decode)
from experiments import v7_contour_field as previous
from experiments.v7_arbitrate import previous as sealed
from experiments.v7_moment_grid import STAGE,SOURCES,GATES,ACTIONS,ARMS
from splatgain.v7_contour import masks,track,policies
from splatgain.v7_replenish import camera
from splatgain.v7_observe import render
from splatgain.v7_moments import change,duplicate,collapse
from splatgain.v5_wire import encode


def folder(s):
    return ROOT/STAGE/("direct"if s in SCENES else "inner")/"maps"/s


def zoom(field,k,T,ev,posterior):
    K,V=camera(k,T,field)
    h,w=ev.shape[1:3]
    mass=field.new_zeros(len(field),6)
    count=torch.zeros_like(mass)
    for j in range(0,len(T),4):
        sl=slice(j,j+4)
        image,opacity,meta=render(field,V[sl],K,h,w)
        t=track(meta,masks(ev[sl],posterior[sl]))
        mass+=t.sum(0)
        count+=(t>.02).sum(0)
    q=policies(mass,count)
    return dict(every=torch.ones_like(q["open"]),twice=1.-q["twice"],learned=1.-q["learned"])


@torch.inference_mode()
def build(s):
    setup()
    torch.cuda.set_per_process_memory_fraction(.095)
    d,rgb,k,T,origin,base,candidate=sensors(s)
    ev=load(s)if s in SCENES else evidence(s)[0]
    out=Seal(STAGE,s,"direct")if s in SCENES else Collector(folder(s),s,hashlib.sha256(candidate).hexdigest())
    out.put("protected",base)
    direct=sealed(s,"interaction_field_11","joint_direct")
    options=dict(candidate=candidate,network=direct,rgbd=readout(s,"rgbd"),strict=readout(s,"strict"))
    net,h=restore("joint",11)
    b=augment(packet(s,"write"),observation(s,"real"))
    result=infer(net,b)
    p=d.new_full(d.shape,-1.)
    p.flatten(1).scatter_(1,b["px"].flatten(1).long(),result["layer"].softmax(-1)[...,1].flatten(1))
    del net,b,result
    stats=[]
    def save(name,field,address,gate):
        raw=encode(field.cpu().numpy())if torch.is_tensor(field)else field
        out.put(name,raw)
        f=decode(raw)
        stats.append(dict(scene=s,arm=name,points=len(f),enabled=int((f[:,10]>.0).sum()),
                source=address,changed=gate,sha=hashlib.sha256(raw).hexdigest()))
    both={}
    gates={}
    for name in SOURCES:
        g=torch.tensor(decode(options[name]),device=d.device)
        save(name,options[name],name,0)
        vote=zoom(g,k,T,ev,p)
        if name in ("strict","rgbd"):
            both[name]=g
            gates[name]=vote
        for a in GATES:
            w=vote[a]
            amount=int((w>0.).sum())
            for method in ACTIONS:
                if method=="duplicate":
                    q=duplicate(g,w)
                else:
                    q=change(g,w,2,method)
                save(name+"_"+a+"_"+method,q,name,amount)
        for mode in ("four","peak","outer","small"):
            w=vote["twice"]
            amount=int((w>0.).sum())
            law="area"if mode in ("four","small")else mode
            q=change(g,w*.35 if mode=="small"else w,4 if mode=="four"else 2,law)
            save(name+"_"+mode,q,name,amount)
        print(s,name,len(g),flush=True)
    for a in GATES:
        gate=(gates["strict"][a]<.5)|(gates["rgbd"][a]<.5)
        name="merge_"+("all"if a=="every"else a)
        save(name,collapse(both["rgbd"],both["strict"],gate),"double",int(gate.sum()))
    out.finish(ARMS)
    emit.save(STAGE+"_edits_"+s,stats)


def queue():
    verify_group(ROOT,"contour_field",16)
    verify_group(ROOT,"interaction_field_11",16)
    tasks={"build_"+s:(set(),"v7_moment_field",["build",s],[str((folder(s)/"sealed.json").relative_to(ROOT)),
                      f"results/{STAGE}_edits_{s}.csv"])for s in OBJECTS}
    done=set(tasks)
    for s in OBJECTS:
        output=f"{STAGE}/direct/results/panel_{s}.csv"if s in SCENES else f"results/{STAGE}_inner_{s}.csv"
        tasks["score_"+s]=(done,"v7_moment_field",["score",s],[output])
    run(STAGE,tasks,2)
    for name,group in (("direct",SCENES),("inner",VALID)):
        values=[];maps=[]
        for s in group:
            f=folder(s)
            t=json.loads((f/"sealed.json").read_text())
            assert [r["arm"]for r in t]==list(ARMS)
            assert all(sha(f/(r["arm"]+".sgx"))==r["field"]for r in t)
            maps.extend(t)
            path=ROOT/STAGE/f"direct/results/panel_{s}.csv"if name=="direct"else ROOT/f"results/{STAGE}_inner_{s}.csv"
            values.extend(read(path))
        emit.save(STAGE+"_"+name,values)
        emit.save(STAGE+"_"+name+"_maps",maps)
    emit.save(STAGE+"_edits",[r for s in OBJECTS for r in read(ROOT/f"results/{STAGE}_edits_{s}.csv")])
    run_panel(STAGE,("direct",))


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    if len(sys.argv)==1:
        queue()
    else:
        action,s=sys.argv[1:]
        assert s in OBJECTS and action in ("build","score")
        if action=="build":
            build(s)
        else:
            with patch.multiple(previous,STAGE=STAGE,ARMS=ARMS):
                previous.evaluate(s)
