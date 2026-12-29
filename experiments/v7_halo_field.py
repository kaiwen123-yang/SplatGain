"""Remove the requirement that the same narrow target has to occupy three preselected rays."""
import sys
import json
import os
import torch
import hashlib
from experiments.v7_map import Seal,score
from experiments.v7_inner import Collector
from experiments.v7_halo_input import stored,STAGE as INPUT,ROOT,OBJECTS,SCENES,VALID,sensors,packet,setup,run,emit,sha,read
from experiments.v7_halo_grid import STAGE,ARMS,GUARD,EXPAND,CASES
from experiments.v7_aperture_fit import restore
from experiments.v7_aperture_eval import covered
from experiments.v7_assay import run_panel
from experiments.v5_summary import verify_group
from splatgain.v7_virtual import intermediate
from splatgain.v7_virtual_fit import fit
from splatgain.v7_halo import confidence,combine,sites
from splatgain.v7_aperture_action import predict,probability,rays,amend
from splatgain.v7_halo_fit import expanded,anchors
from splatgain.v5_wire import decode


def proposals(table,b,op,mode):
    _,fg,bg=probability(b,op)
    centers=None
    if mode in ("geometric","bright","colour","steady"):
        a,c=confidence(table,mode)
    else:
        a,c,mask=combine(table,b["px"],fg,bg)
        if mode=="masked":
            a*=mask
            c*=mask
        if mode=="adjacent":
            centers=mask
        if mode=="shift":
            c=c.roll(19,2)
    method=mode if mode in ("flat","spread","flex")else "ridge"
    count=512 if mode=="wide"else 144
    # Work in small view blocks. Each camera gets the same independently ranked budget.
    output=[]
    for i in range(0,len(table),4):
        sl=slice(i,i+4)
        v,x,z,w=sites(table[sl],a[sl],c[sl],7 if mode=="seven"else 3,
                      method=method,centers=None if centers is None else centers[sl],maximum=count)
        output.append((v+i,x,z,w))
    f,ix,z,w=(torch.cat(parts)for parts in zip(*output,strict=True))
    assert torch.all(z[:,[0,2]]>z[:,1:2]+.1)
    assert (ix>=0).all()and (ix<table.shape[1]*table.shape[2]).all()
    return f,ix,z,w


def folder(s):
    return ROOT/STAGE/("direct"if s in SCENES else "inner")/"maps"/s


@torch.inference_mode()
def build(s):
    setup()
    torch.cuda.set_per_process_memory_fraction(.087)
    d,rgb,k,T,g,base,raw=sensors(s)
    uid=hashlib.sha256(raw).hexdigest()
    sink=Seal(STAGE,s,"direct")if s in SCENES else Collector(folder(s),s,uid)
    table=stored(s)
    Q=intermediate(T)
    h,w=d.shape[-2:]
    guards=anchors(g,k,T,d)
    evidence=rays(g,k,T,h,w,guards)
    b=packet(s,"middle")
    network,model=restore("joint",11)
    result=predict(network,b)
    del network
    stats=[]
    def put(label,code,total=0,applied=0):
        sink.put(label,code)
        stats.append(dict(scene=s,arm=label,initial=uid,selected=total,used=applied,
                     model="none"if label.split("_")[0]in
                     ("protected","candidate","geometric","bright","colour","steady")else model,
                     points=len(decode(code))))
        print(label,total,applied,len(code),flush=True)
    put("protected",base)
    put("candidate",raw)
    track={}
    for name in CASES:
        group=proposals(table,b,result,name)
        total=len(group[0])
        track[name]=tuple(q.cpu()for q in group[:2])
        data=rays(g,k,Q,h,w,group)
        count=0 if data is None else len(data[0])
        _,q,_=next(fit(g,data,steps=(16,),protect=evidence,strength=4.))
        put(name,amend(raw,q),total,count)
        del data
        if name in GUARD:
            put(name+"_guard",covered(raw,g,q,k,T,d),total,count)
        if name in EXPAND:
            pairs=dict(expanded(g,raw,table,k,Q,T,d,guards,group))
            assert pairs["initial"]==raw
            put(name+"_gain",pairs["both"],total)
            more=dict(expanded(g,raw,table,k,Q,T,d,guards,group,append=True,protect=True))
            put(name+"_growth",more["both"],total)
            put(name+"_coverage",more["guard"],total)
            put(name+"_vacant",more["initial"],total)
    sink.finish(ARMS)
    f=folder(s)/"nominated.pt"
    torch.save(track,f.with_suffix(".part"))
    f.with_suffix(".part").replace(f)
    emit.save(STAGE+"_edits_"+s,stats)


def assess(s):
    setup()
    if s in SCENES:
        score(STAGE,s,"direct",ARMS)
    else:
        from experiments.v7_inner import assess as evaluate,clouds,probes
        assert s in VALID
        torch.cuda.set_per_process_memory_fraction(.088)
        path=folder(s)
        records=json.loads((path/"sealed.json").read_text())
        assert [q["arm"]for q in records]==list(ARMS)
        emit.save(STAGE+"_inner_"+s,evaluate(s,list(probes(s)),clouds(path,records)))


def queue():
    verify_group(ROOT,INPUT,8)
    verify_group(ROOT,"aperture_field_11",16)
    tasks={"build_"+s:(set(),"v7_halo_field",["build",s],[str((folder(s)/k).relative_to(ROOT))
           for k in ("sealed.json","nominated.pt")]+[f"results/{STAGE}_edits_{s}.csv"])for s in OBJECTS}
    done=set(tasks)
    for s in OBJECTS:
        out=f"{STAGE}/direct/results/panel_{s}.csv"if s in SCENES else f"results/{STAGE}_inner_{s}.csv"
        tasks["test_"+s]=(done,"v7_halo_field",["test",s],[out])
    run(STAGE,tasks,int(os.environ.get("SG_HALO_WORKERS","2")))
    for mode,names in (("inner",VALID),("direct",SCENES)):
        maps=[];scores=[]
        for s in names:
            rec=json.loads((folder(s)/"sealed.json").read_text())
            assert [t["arm"]for t in rec]==list(ARMS)
            assert all(t["field"]==sha(folder(s)/(t["arm"]+".sgx"))for t in rec)
            maps.extend(rec)
            path=ROOT/f"results/{STAGE}_inner_{s}.csv"if mode=="inner"else ROOT/STAGE/"direct/results"/f"panel_{s}.csv"
            scores.extend(read(path))
        emit.save(STAGE+"_"+mode+"_maps",maps)
        emit.save(STAGE+"_"+mode,scores)
    emit.save(STAGE+"_edits",[r for s in OBJECTS for r in read(ROOT/f"results/{STAGE}_edits_{s}.csv")])
    run_panel(STAGE,("direct",))


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        action,s=sys.argv[1:]
        assert action in ("build","test")and s in OBJECTS
        (build if action=="build"else assess)(s)
    else:
        queue()
