"""Read M using L's unchanged physical writer on real measurement planes."""
import os
import json
import sys
import hashlib
from unittest.mock import patch
import torch
from experiments import v7_observed_field as writer
from experiments.v7_interdependence import verify,restore
from experiments.v7_interaction_grid import ACTORS,ARMS,SWITCHES,stage
from experiments.v7_aperture_packet import OBJECTS,SCENES,VALID
from experiments.v7_map import ROOT,setup,Seal,run,read,emit,sha
from experiments.v7_observed_field import (Collector,augment,packet,observation,anchors,infer,shift,
    birth,retire,encode,decode,calibrated,fitted,covered,amend)
from experiments.v7_assay import run_panel
from experiments.v5_summary import verify_group


def folder(s,j):
    return ROOT/stage(j)/("direct"if s in SCENES else "inner")/"maps"/s


@torch.inference_mode()
def build(s,j):
    setup()
    torch.cuda.set_per_process_memory_fraction(.085)
    d,rgb,k,T,g,base,raw=writer.sensors(s)
    uid=hashlib.sha256(raw).hexdigest()
    tag=stage(j)
    sink=Seal(tag,s,"direct")if s in SCENES else Collector(folder(s,j),s,uid)
    b=augment(packet(s,"write"),observation(s,"real"))
    h,w=d.shape[-2:]
    evidence=anchors(g,k,T,d)
    rows=[]
    def put(name,code,model="none",total=0,used=0):
        sink.put(name,code)
        rows.append(dict(scene=s,arm=name,seed=j,model=model,points=len(decode(code)),rays=total,usable=used))
        print(name,rows[-1]["points"],total,used,flush=True)
    put("protected",base)
    put("candidate",raw)
    for kind in ACTORS:
        net,model=restore(kind,j)
        result=infer(net,b)
        positions=shift(T,result["pose"])
        old=retire(g,b,result)
        extra=birth(b,result,k,positions,h,w)
        put(kind+"_direct",encode(torch.cat([old,extra]).cpu().numpy()),model)
        def update(name,choice):
            pose=shift(T,choice["pose"])
            q,total,used=fitted(g,b,calibrated(choice),pose,k,h,w,evidence,"open")
            put(name,amend(raw,q),model,total,used)
            return q,total,used
        q,count,used=update(kind+"_calibrated",result)
        put(kind+"_guard",covered(raw,g,q,k,T,d),model,count,used)
        if kind=="joint":
            for variant in SWITCHES:
                update("joint_test_"+variant,infer(net,b,variant))
        del net,result,q
    sink.finish(ARMS)
    emit.save(tag+"_edits_"+s,rows)


def queue(j):
    tag=stage(j)
    verify_group(ROOT,"observed_packets",28)
    verify_group(ROOT,f"interdependent_{j}",len(ACTORS))
    for k in ACTORS:
        verify(k,j)
    jobs={"build_"+s:(set(),"v7_interaction_field",[str(j),"build",s],
               [str((folder(s,j)/"sealed.json").relative_to(ROOT)),f"results/{tag}_edits_{s}.csv"])for s in OBJECTS}
    deps=set(jobs)
    for s in OBJECTS:
        output=f"{tag}/direct/results/panel_{s}.csv"if s in SCENES else f"results/{tag}_inner_{s}.csv"
        jobs["eval_"+s]=(deps,"v7_interaction_field",[str(j),"eval",s],[output])
    run(tag,jobs,int(os.environ.get("SG_RELATION_WORKERS","2")))
    for mode,names in (("direct",SCENES),("inner",VALID)):
        rows=[];maps=[]
        for s in names:
            path=folder(s,j)
            fields=json.loads((path/"sealed.json").read_text())
            assert [t["arm"]for t in fields]==list(ARMS)
            assert all(sha(path/(q["arm"]+".sgx"))==q["field"]for q in fields)
            maps.extend(fields)
            f=ROOT/tag/f"direct/results/panel_{s}.csv"if mode=="direct"else ROOT/f"results/{tag}_inner_{s}.csv"
            rows.extend(read(f))
        emit.save(tag+"_"+mode,rows)
        emit.save(tag+"_"+mode+"_maps",maps)
    emit.save(tag+"_edits",[t for s in OBJECTS for t in read(ROOT/f"results/{tag}_edits_{s}.csv")])
    run_panel(tag,("direct",))


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    j=int(sys.argv[1])
    if len(sys.argv)==2:
        queue(j)
    else:
        action,s=sys.argv[2:]
        assert s in OBJECTS and action in ("build","eval")
        if action=="build":
            build(s,j)
        else:
            with patch.multiple(writer,ARMS=ARMS,stage=stage):
                writer.assess(s,j)
