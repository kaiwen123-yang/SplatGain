"""Can the dense openings survive a physical vote against pushing true surfaces too far?"""
import os
import json
import sys
import torch
import numpy as np
from experiments.v7_map import ROOT,setup,Seal,score,run,read,emit,sha
from experiments.v7_inner import Collector
from experiments.v7_assay import run_panel
from experiments.v7_aperture_packet import OBJECTS,SCENES,VALID,sensors,evidence
from experiments.v7_peel import load
from experiments.v7_arbitrate_grid import STAGE,ARMS,ORIGINS,TESTS
from experiments.v5_summary import verify_group
from splatgain.v7_arbitrate import paired,decisions,permutation,save,protected
from splatgain.v7_barrier import replace_opacity
from splatgain.v7_lock import opacity
from splatgain.v5_wire import encode,decode


def folder(s,stage):
    return ROOT/stage/("direct"if s in SCENES else "inner")/"maps"/s


def previous(s,stage,name):
    d=folder(s,stage)
    row,=[t for t in json.loads((d/"sealed.json").read_text())if t["arm"]==name]
    f=d/(name+".sgx")
    assert sha(f)==row["field"]
    return f.read_bytes()


def donors(s):
    def get(name):
        return previous(s,"halo_field",name)
    raw=get("candidate")
    source=get("colour_vacant")
    target=get("colour_coverage")
    yield "gain",raw,get("colour_gain")
    yield "coverage",source,target
    # The old address range is the same in K and the full-frame proposal.
    # Keep the K births at both endpoints, then switch only the supported flank changes.
    learned=previous(s,"aperture_field_11","joint_direct")
    n=len(decode(raw))
    x=decode(source)
    y=decode(learned)
    assert np.array_equal(x[:n,10],decode(raw)[:,10])
    assert len(y)>=n and (abs(y[:n,:3]-x[:n,:3])<.0015).all()
    a=opacity(source).astype("i")
    b=opacity(target).astype("i")
    base=encode(np.concatenate([y,x[n:]]))
    start=opacity(base)
    end=start.copy()
    end[:n]=(start[:n].astype("i")+b[:n]-a[:n]).clip(0,255).astype("u1")
    end[len(y):]=b[n:]
    yield "coupled",base,replace_opacity(base,end)


@torch.inference_mode()
def build(s):
    import hashlib
    setup()
    torch.cuda.set_per_process_memory_fraction(.073)
    d,rgb,k,T,g,base,raw=sensors(s)
    ev=load(s)if s in SCENES else evidence(s)[0]
    uid=hashlib.sha256(raw).hexdigest()
    out=Seal(STAGE,s,"direct")if s in SCENES else Collector(folder(s,STAGE),s,uid)
    out.put("protected",base)
    out.put("candidate",raw)
    out.put("network",previous(s,"aperture_field_11","joint_direct"))
    meta=[]
    for origin,first,second in donors(s):
        a,b=opacity(first),opacity(second)
        assert replace_opacity(first,b)==second
        start=torch.tensor(a,device=g.device)
        end=torch.tensor(b,device=g.device)
        stats=paired(first,a,b,k,T,d,rgb,ev)
        policies=decisions(stats,start,end)
        policies["shuffled"]=permutation(policies["cover"],start,end)
        def put(tag,code):
            name=origin+"_"+tag
            out.put(name,code)
            q=opacity(code)
            delta=q.astype(int)-a.astype(int)
            meta.append(dict(scene=s,arm=name,less=int((delta<0).sum()),more=int((delta>0).sum()),
                             total=int(abs(delta).sum()),atoms=len(delta),net=int(delta.sum())))
        put("source",first)
        put("target",second)
        accepted=save(first,start,end,policies["cover"])
        for tag in TESTS:
            if tag=="barrier":
                payload=protected(first,a,opacity(accepted),k,T,d)
            else:
                payload=save(first,start,end,policies[tag])
            put(tag,payload)
        del stats
        print(s,origin,len(meta),flush=True)
    out.finish(ARMS)
    emit.save(f"withdrawal_change_{s}",meta)


def evaluate(s):
    setup()
    if s in SCENES:
        score(STAGE,s,"direct",ARMS)
    else:
        from experiments.v7_inner import assess,probes,clouds
        assert s in VALID
        torch.cuda.set_per_process_memory_fraction(.085)
        f=folder(s,STAGE)
        rec=json.loads((f/"sealed.json").read_text())
        assert [t["arm"]for t in rec]==list(ARMS)
        emit.save(f"{STAGE}_inner_{s}",assess(s,list(probes(s)),clouds(f,rec)))


def queue():
    verify_group(ROOT,"halo_field",16)
    verify_group(ROOT,"aperture_field_11",16)
    tasks={"build_"+s:(set(),"v7_arbitrate",["build",s],
         [str((folder(s,STAGE)/"sealed.json").relative_to(ROOT)),f"results/withdrawal_change_{s}.csv"])for s in OBJECTS}
    done=set(tasks)
    for s in OBJECTS:
        out=f"{STAGE}/direct/results/panel_{s}.csv"if s in SCENES else f"results/{STAGE}_inner_{s}.csv"
        tasks["test_"+s]=(done,"v7_arbitrate",["score",s],[out])
    run(STAGE,tasks,1)
    for mode,scenes in (("direct",SCENES),("inner",VALID)):
        fields=[]
        scores=[]
        for s in scenes:
            p=folder(s,STAGE)
            rec=json.loads((p/"sealed.json").read_text())
            assert [q["arm"] for q in rec]==list(ARMS)
            assert all(q["field"]==sha(p/(q["arm"]+".sgx"))for q in rec)
            fields.extend(rec)
            src=ROOT/STAGE/"direct/results"/f"panel_{s}.csv"if s in SCENES else ROOT/f"results/{STAGE}_inner_{s}.csv"
            scores.extend(read(src))
        emit.save(STAGE+"_"+mode,scores)
        emit.save(STAGE+"_"+mode+"_maps",fields)
    emit.save("withdrawal_change",[t for s in OBJECTS for t in read(ROOT/f"results/withdrawal_change_{s}.csv")])
    run_panel(STAGE,("direct",))


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    if len(sys.argv)==1:
        queue()
    else:
        assert sys.argv[2]in OBJECTS and sys.argv[1]in ("build","score")
        (build if sys.argv[1]=="build"else evaluate)(sys.argv[2])
