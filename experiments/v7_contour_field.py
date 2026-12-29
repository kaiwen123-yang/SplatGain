"""Compare spatial selection, optical depth and footprint compensation on two shared endpoints."""
import os
import sys
import json
import hashlib
import torch
from experiments.v7_map import ROOT,setup,Seal,score,run,sha,emit,read
from experiments.v7_contour_basis import HERE as BANK
from experiments.v7_aperture_packet import sensors,SCENES,VALID,OBJECTS,packet,evidence
from experiments.v7_observed_field import augment,observation,infer,Collector
from experiments.v7_interdependence import restore,verify
from experiments.v7_contour_grid import ARMS,STAGE,TINT,POLICIES
from experiments.v7_riskblend import original
from experiments.v7_peel import load
from experiments.v7_assay import run_panel
from experiments.v5_summary import verify_group
from splatgain.v7_contour import importance,policies,assign
from splatgain.v7_riskblend import coordinate_map,commit
from splatgain.v7_rgb import correct
from splatgain.v5_wire import decode,encode


def readout(s,k):
    if s in SCENES:
        return original(s,k)
    if s not in VALID:
        raise ValueError("development split only")
    name=k+"_288"
    path=BANK/s
    rec,=[r for r in json.loads((path/"sealed.json").read_text())if r["arm"]==name]
    assert sha(path/(name+".sgx"))==rec["field"]
    return (path/(name+".sgx")).read_bytes()


def folder(s):
    return ROOT/STAGE/("direct"if s in SCENES else "inner")/"maps"/s


@torch.inference_mode()
def build(s):
    setup()
    torch.cuda.set_per_process_memory_fraction(.095)
    d,rgb,k,T,origin,base,candidate=sensors(s)
    ev=load(s)if s in SCENES else evidence(s)[0]
    uid=hashlib.sha256(candidate).hexdigest()
    out=Seal(STAGE,s,"direct")if s in SCENES else Collector(folder(s),s,uid)
    left,right=readout(s,"rgbd"),readout(s,"strict")
    for name,raw in zip(ARMS[:4],(base,candidate,left,right),strict=True):
        out.put(name,raw)
    first=torch.tensor(decode(left),device=d.device)
    second=torch.tensor(decode(right),device=d.device)
    n=len(first)
    code,atoms=coordinate_map(first,second)
    out.put("left",commit(code,atoms,d.new_zeros(n),"linear"))
    out.put("right",commit(code,atoms,d.new_ones(n),"linear"))
    net,h=restore("joint",11)
    block=augment(packet(s,"write"),observation(s,"real"))
    prediction=infer(net,block)
    confidence=prediction["layer"].softmax(-1)[...,1]
    posterior=d.new_full(d.shape,-1.)
    posterior.flatten(1).scatter_(1,block["px"].long().flatten(1),confidence.flatten(1))
    del net,block,prediction
    mass,count=importance(atoms,k,T,ev,posterior)
    votes=policies(mass,count)
    assert tuple(votes)==POLICIES
    stats=[]
    def put(name,field,weights,model):
        code=encode(field.cpu().numpy())
        out.put(name,code)
        values=decode(code)
        stats.append(dict(scene=s,arm=name,total=n,chosen=int((weights>0).sum()),
                   weight=float(weights.double().sum()),actual=int((values[:,10]>0).sum()),
                   model=model))
    for name,weights in votes.items():
        model=h if name in ("learned","checked")else "none"
        for method in ("linear","thick","area"):
            q=assign(atoms,weights,method)
            put(name+"_"+method,q,weights,model)
            if method=="thick"and name in TINT:
                tint=q.clone()
                for _ in range(2):
                    tint[:,11:]=(tint[:,11:]+.8*correct(tint,first,k,T,(d,rgb),step=1)).clamp(0.,1.)
                put(name+"_tint",tint,weights,model)
        print(s,name,int((weights>0).sum()),n,flush=True)
    out.finish(ARMS)
    emit.save(STAGE+"_edits_"+s,stats)


def evaluate(s):
    setup()
    if s in SCENES:
        score(STAGE,s,"direct",ARMS)
    else:
        from experiments.v7_inner import assess,probes,clouds
        assert s in VALID
        torch.cuda.set_per_process_memory_fraction(.105)
        p=folder(s)
        records=json.loads((p/"sealed.json").read_text())
        assert [t["arm"]for t in records]==list(ARMS)
        emit.save(STAGE+"_inner_"+s,assess(s,list(probes(s)),clouds(p,records)))


def queue():
    verify_group(ROOT,"contour_basis",4)
    verify_group(ROOT,"riskblend",8)
    verify("joint",11)
    jobs={"build_"+s:(set(),"v7_contour_field",["build",s],[str((folder(s)/"sealed.json").relative_to(ROOT)),
          f"results/{STAGE}_edits_{s}.csv"])for s in OBJECTS}
    done=set(jobs)
    for s in OBJECTS:
        dst=f"{STAGE}/direct/results/panel_{s}.csv"if s in SCENES else f"results/{STAGE}_inner_{s}.csv"
        jobs["assess_"+s]=(done,"v7_contour_field",["score",s],[dst])
    run(STAGE,jobs,2)
    for mode,scenes in (("direct",SCENES),("inner",VALID)):
        rows=[];maps=[]
        for s in scenes:
            p=folder(s)
            records=json.loads((p/"sealed.json").read_text())
            assert [t["arm"]for t in records]==list(ARMS)
            assert all(t["field"]==sha(p/(t["arm"]+".sgx"))for t in records)
            maps.extend(records)
            f=ROOT/STAGE/"direct/results"/f"panel_{s}.csv" if mode=="direct"else ROOT/f"results/{STAGE}_inner_{s}.csv"
            rows.extend(read(f))
        emit.save(f"{STAGE}_{mode}",rows)
        emit.save(f"{STAGE}_{mode}_maps",maps)
    emit.save(STAGE+"_edits",[r for s in OBJECTS for r in read(ROOT/f"results/{STAGE}_edits_{s}.csv")])
    run_panel(STAGE,("direct",))


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    if sys.argv[1:]:
        action,s=sys.argv[1:]
        assert s in OBJECTS and action in ("build","score")
        (build if action=="build"else evaluate)(s)
    else:
        queue()
