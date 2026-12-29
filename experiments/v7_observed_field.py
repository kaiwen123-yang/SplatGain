"""L sees a real, full, writing frame only. Never supply a sensor image at an intermediate or query camera."""
import sys
import os
import json
import hashlib
import torch
from experiments.v7_observed_fit import observation,restore,verify
from experiments.v7_aperture_packet import OBJECTS,SCENES,VALID,sensors,packet
from experiments.v7_observed_grid import ARMS,CONTROLS,stage,ACTORS
from experiments.v7_map import ROOT,setup,Seal,score,run,sha,emit,read
from experiments.v7_inner import Collector
from experiments.v7_aperture_eval import anchors,fitted,covered
from experiments.v7_assay import run_panel
from experiments.v5_summary import verify_group
from splatgain.v7_observed_net import MEASURE
from splatgain.v7_aperture_action import geometric,retire,shift,birth,amend
from splatgain.v5_wire import decode,encode


def augment(b,extra):
    result=dict(b)
    for k,v in extra.items():
        result[k]=v.cuda(non_blocking=True)
    return result


@torch.inference_mode()
def infer(net,b,variant="live"):
    f,p,n=b["px"].shape
    pieces=f*(p//32)
    frame={"correction","links","curvature"}
    def prepare(k,v):
        if k in frame:
            return v.repeat_interleave(p//32,dim=0)
        return v.reshape(pieces,32,*v.shape[2:])
    data={k:prepare(k,b[k])for k in MEASURE}
    groups=[]
    for j in range(0,pieces,5):
        with torch.autocast("cuda",dtype=torch.bfloat16):
            record=net({k:v[j:j+5]for k,v in data.items()},variant)
        groups.append({k:record[k].float()for k in ("layer","cause","pose","birth","old")})
    out={k:torch.cat([q[k]for q in groups])for k in groups[0]}
    out["pose"]=out["pose"].reshape(f,-1,6).median(1).values
    for k in ("old","birth","layer","cause"):
        u=out[k]
        out[k]=u.reshape(f,p,*u.shape[2:])
    assert all(t.isfinite().all()for t in out.values())
    return out


def calibrated(op):
    # Undo the K writer's fixed inverse-frequency offset for L's nearly balanced posterior.
    w=op["layer"].new_tensor([1.,2.75,1.])
    return dict(op,layer=op["layer"]+w.log())


def folder(s,j):
    return ROOT/stage(j)/("direct"if s in SCENES else "inner")/"maps"/s


@torch.inference_mode()
def build(s,j):
    setup()
    torch.cuda.set_per_process_memory_fraction(.077)
    d,rgb,k,T,g,base,raw=sensors(s)
    uid=hashlib.sha256(raw).hexdigest()
    group=stage(j)
    sink=Seal(group,s,"direct")if s in SCENES else Collector(folder(s,j),s,uid)
    b=augment(packet(s,"write"),observation(s,"real"))
    h,w=d.shape[-2:]
    before=g[:,10].cpu().numpy()
    rows=[]
    def put(name,code,weight="none",total=0,used=0):
        cloud=sink.put(name,code)
        f=decode(code)if cloud is None else cloud
        delta=f[:len(g),10]-before if name!="protected"else before*0.
        rows.append(dict(scene=s,seed=j,arm=name,model=weight,rays=total,usable=used,points=len(f),
              less=int((delta<-.0001).sum()),more=int((delta>.0001).sum()),born=max(0,len(f)-len(g))))
        print(name,len(f),total,used,flush=True)
    put("protected",base)
    put("candidate",raw)
    protect=anchors(g,k,T,d)
    def one(tag,op,id,mode="open",start=g,initial=raw,guard=protect):
        M=shift(T,op["pose"])
        q,number,used=fitted(start,b,op,M,k,h,w,guard,mode)
        put(tag,amend(initial,q),id,number,used)
        return q,number,used
    one("geometry",geometric(b),"none")
    for kind in ACTORS:
        net,id=restore(kind,j)
        op=infer(net,b)
        decision=calibrated(op)
        move=shift(T,op["pose"])
        previous=retire(g,b,op)
        extra=birth(b,op,k,move,h,w)
        joint=encode(torch.cat([previous,extra]).cpu().numpy())
        put(kind+"_direct",joint,id)
        one(kind+"_shared",op,id)
        q,total,used=one(kind+"_calibrated",decision,id)
        put(kind+"_guard",covered(raw,g,q,k,T,d),id,total,used)
        if kind=="joint":
            one("static",dict(decision,pose=torch.zeros_like(op["pose"])),id)
            one("relative",dict(decision,pose=b["links"][:,:6].float()),id)
            one("alignment",dict(decision,pose=b["correction"].float()),id)
            put("peaks",amend(raw,previous),id)
            put("births",encode(torch.cat([g,extra]).cpu().numpy()),id)
            uncorrected=birth(b,op,k,T,h,w)
            put("registration",encode(torch.cat([previous,uncorrected]).cpu().numpy()),id)
            one("strict",decision,id,mode="strict")
            current=torch.tensor(decode(joint),device=g.device)
            one("fitted",decision,id,start=current,initial=joint,guard=anchors(current,k,T,d))
            for variant in CONTROLS:
                one(variant,calibrated(infer(net,b,variant)),id)
        del net,op,previous,extra
    sink.finish(ARMS)
    emit.save(group+"_edits_"+s,rows)


def assess(s,j):
    setup()
    if s in SCENES:
        score(stage(j),s,"direct",ARMS)
    else:
        from experiments.v7_inner import assess as metrics,clouds,probes
        assert s in VALID
        torch.cuda.set_per_process_memory_fraction(.094)
        p=folder(s,j)
        rec=json.loads((p/"sealed.json").read_text())
        assert [t["arm"]for t in rec]==list(ARMS)
        emit.save(stage(j)+"_inner_"+s,metrics(s,list(probes(s)),clouds(p,rec)))


def launch(j):
    tag=stage(j)
    verify_group(ROOT,"observed_packets",28)
    verify_group(ROOT,f"observed_fit_{j}",5)
    for kind in ACTORS:
        verify(kind,j)
    jobs={"build_"+s:(set(),"v7_observed_field",[str(j),"build",s],
             [str((folder(s,j)/"sealed.json").relative_to(ROOT)),f"results/{tag}_edits_{s}.csv"])for s in OBJECTS}
    done=set(jobs)
    for s in OBJECTS:
        output=f"{tag}/direct/results/panel_{s}.csv"if s in SCENES else f"results/{tag}_inner_{s}.csv"
        jobs["eval_"+s]=(done,"v7_observed_field",[str(j),"eval",s],[output])
    run(tag,jobs,int(os.environ.get("SG_L_EVAL_WORKERS","2")))
    for mode,names in (("direct",SCENES),("inner",VALID)):
        rows=[]
        fields=[]
        for s in names:
            p=folder(s,j)
            rec=json.loads((p/"sealed.json").read_text())
            assert [x["arm"]for x in rec]==list(ARMS)
            assert all(sha(p/(q["arm"]+".sgx"))==q["field"]for q in rec)
            fields.extend(rec)
            file=ROOT/tag/f"direct/results/panel_{s}.csv"if mode=="direct"else ROOT/f"results/{tag}_inner_{s}.csv"
            rows.extend(read(file))
        emit.save(tag+"_"+mode,rows)
        emit.save(tag+"_"+mode+"_maps",fields)
    emit.save(tag+"_edits",[t for s in OBJECTS for t in read(ROOT/f"results/{tag}_edits_{s}.csv")])
    run_panel(tag,("direct",))


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    j=int(sys.argv[1])
    if len(sys.argv)==2:
        launch(j)
    else:
        label,s=sys.argv[2:]
        assert label in ("build","eval")and s in OBJECTS
        (build if label=="build"else assess)(s,j)
