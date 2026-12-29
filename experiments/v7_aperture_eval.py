"""Matched actual SGX fields for K, with and without further optical fitting."""
import os
import sys
import json
import hashlib
import torch
from experiments.v7_map import ROOT,setup,Seal,score,run,sha,emit,read
from experiments.v7_aperture_packet import OBJECTS,SCENES,VALID,sensors,packet
from experiments.v7_aperture_grid import ARMS,stage,VARIANTS,NAMES
from experiments.v7_aperture_fit import restore,verify
from experiments.v7_inner import Collector
from experiments.v7_assay import run_panel
from experiments.v5_summary import verify_group
from splatgain.v7_aperture_action import predict,geometric,retire,shift,birth,choose,rays,amend
from splatgain.v7_virtual_fit import fit,rows
from splatgain.v7_virtual import intermediate
from splatgain.v7_barrier import interval,replace_opacity
from splatgain.v7_replenish import camera
from splatgain.v5_wire import decode,encode


def folder(s,j):
    return ROOT/stage(j)/("direct"if s in SCENES else "inner")/"maps"/s


def anchors(f,k,T,d):
    K,V=camera(k,T,f)
    return rows(f,K,V,*d.shape[-2:],source=d,maximum=512)[0]


def fitted(g,b,op,M,k,h,w,protect,mode):
    sites=choose(b,op,h,w,mode)
    data=rays(g,k,M,h,w,sites)
    total=len(sites[0])
    used=0 if data is None else len(data[0])
    _,q,_=next(fit(g,data,steps=(16,),protect=protect,strength=4.))
    return q,total,used


def covered(raw,g,q,k,T,d):
    a=(g[:,10]*255.).round().byte().cpu().numpy()
    y=(q[:,10]*255.).round().byte().cpu().numpy()
    answer=interval(raw,a,y,k,T,d,modes=("coverage",),batch=4)
    return replace_opacity(raw,answer["coverage"][0])


@torch.inference_mode()
def build(s,j):
    setup()
    torch.cuda.set_per_process_memory_fraction(.076)
    d,rgb,k,T,g,base,raw=sensors(s)
    uid=hashlib.sha256(raw).hexdigest()
    group=stage(j)
    sink=Seal(group,s,"direct")if s in SCENES else Collector(folder(s,j),s,uid)
    h,w=d.shape[-2:]
    stats=[]
    def put(name,code,model="none",total=0,used=0):
        cloud=sink.put(name,code)
        f=decode(code)if cloud is None else cloud
        delta=f[:len(g),10]-before if name!="protected"else before*0.
        stats.append(dict(scene=s,seed=j,arm=name,model=model,rays=total,usable=used,
             reduced=int((delta<-.0001).sum()),increased=int((delta>.0001).sum()),
             born=max(0,len(f)-len(g))))
        print(name,total,used,len(f),flush=True)
    before=g[:,10].cpu().numpy()
    put("protected",base)
    put("candidate",raw)
    b=packet(s,"middle")
    Q=intermediate(T)
    guard=anchors(g,k,T,d)
    def one(name,op,model,mode="open",*,start=g,payload=raw,block=b,U=Q,protect=guard,static=False):
        M=U if static else shift(U,op["pose"])
        q,total,used=fitted(start,block,op,M,k,h,w,protect,mode)
        put(name,amend(payload,q),model,total,used)
        return q,total,used
    reference=geometric(b)
    one("geometry",reference,"none")
    one("geometry_strict",reference,"none","strict")
    for kind in NAMES:
        net,model=restore(kind,j)
        op=predict(net,b)
        M=shift(Q,op["pose"])
        opt=retire(g,b,op)
        new=birth(b,op,k,M,h,w)
        updated=encode(torch.cat([opt,new]).cpu().numpy())
        put(kind+"_direct",updated,model)
        field=torch.tensor(decode(updated),device=g.device)
        one(kind+"_align",op,model,start=field,payload=updated,protect=anchors(field,k,T,d))
        q,total,used=one(kind+"_shared",op,model)
        put(kind+"_guard",covered(raw,g,q,k,T,d),model,total,used)
        for mode in ("both","strict","individual"):
            one(kind+"_"+mode,op,model,mode)
        if kind=="joint":
            one("camera_zero",op,model,static=True)
            put("old_only",amend(raw,opt),model)
            put("birth_only",encode(torch.cat([g,new]).cpu().numpy()),model)
            for name,mode in (("focused","focus"),("permuted","roll"),("no_rear","front"),("force_rear","rear")):
                one(name,op,model,mode)
            written=packet(s,"write")
            one("write",predict(net,written),model,block=written,U=T)
            del written
            for variant in VARIANTS:
                one(variant,predict(net,b,variant),model)
        del net,op,field
    sink.finish(ARMS)
    emit.save(group+"_edits_"+s,stats)


def evaluate(s,j):
    from experiments.v7_inner import assess,clouds,probes
    setup()
    torch.cuda.set_per_process_memory_fraction(.12)
    if s in SCENES:
        score(stage(j),s,"direct",ARMS)
    else:
        assert s in VALID
        path=folder(s,j)
        records=json.loads((path/"sealed.json").read_text())
        assert [q["arm"]for q in records]==list(ARMS)
        emit.save(stage(j)+"_inner_"+s,assess(s,list(probes(s)),clouds(path,records)))


def queue(j):
    group=stage(j)
    verify_group(ROOT,"registration_inputs",8)
    verify_group(ROOT,"aperture_fit_"+str(j),5)
    for k in NAMES:
        verify(k,j)
    tasks={}
    for s in OBJECTS:
        name=str((folder(s,j)/"sealed.json").relative_to(ROOT))
        tasks["build_"+s]=(set(),"v7_aperture_eval",[str(j),"build",s],[name,f"results/{group}_edits_{s}.csv"])
    sealed=set(tasks)
    for s in OBJECTS:
        dest=(f"{group}/direct/results/panel_{s}.csv"if s in SCENES else f"results/{group}_inner_{s}.csv")
        tasks["evaluate_"+s]=(sealed,"v7_aperture_eval",[str(j),"score",s],[dest])
    run(group,tasks,int(os.getenv("SG_OPTICAL_WORKERS","2")))
    for name,scenes in (("direct",SCENES),("inner",VALID)):
        result=[]
        maps=[]
        for s in scenes:
            rows=json.loads((folder(s,j)/"sealed.json").read_text())
            assert [t["arm"]for t in rows]==list(ARMS)
            assert all(t["field"]==sha(folder(s,j)/(t["arm"]+".sgx"))for t in rows)
            f=ROOT/group/"direct/results"/f"panel_{s}.csv"if name=="direct"else ROOT/f"results/{group}_inner_{s}.csv"
            result.extend(read(f))
            maps.extend(rows)
        emit.save(group+"_"+name,result)
        emit.save(group+"_"+name+"_maps",maps)
    emit.save(group+"_edits",[r for s in OBJECTS for r in read(ROOT/f"results/{group}_edits_{s}.csv")])
    run_panel(group,("direct",))


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    seed=int(sys.argv[1])
    if len(sys.argv)==2:
        queue(seed)
    else:
        assert sys.argv[3]in OBJECTS and sys.argv[2]in ("build","score")
        (build if sys.argv[2]=="build"else evaluate)(sys.argv[3],seed)
