"""Teacher-only exact intervention replay. No held data and no change to the inference input.

Measure a fixed provider at every nominated write ray on all 20 fit and 4
development objects. Store its proposed local responses and exact rendered
costs together as *training targets*, never as tokens or prediction inputs.
"""
import os
import sys
import json
import torch
from experiments.v7_map import ROOT,setup,run,emit,read,sha,atomic
from experiments.v7_aperture_data import ROOTS,TRAIN,perturb,source,sealed,capture,dump
from experiments.v7_aperture_fit import stored,VERSIONS
from experiments.v7_counter_field import predict,restore
from experiments.v7_observed_apply import previous
from experiments.v5_summary import verify_group
from splatgain.v7_countervalue import projection,alternatives,allocation,cost
from splatgain.v7_countercommit import continuous,retire,shift
from splatgain.v7_barrier import replace_opacity
from splatgain.v7_lock import opacity
from splatgain.v5_wire import encode,decode

STAGE="physical_teacher"
HOME=ROOT/STAGE


def render_eight(g,b,decision,k,U,size):
    # All four maps at a given pose use exactly the same coordinate grid and
    # birth slots. Camera intervention also changes how new points are placed.
    moved=shift(U,decision["pose"])
    old=retire(g,b,decision)
    base=opacity(encode(g.cpu().numpy()))
    y=[None]*8
    sizes=[]
    for camera,Q in enumerate((U,moved)):
        extra=continuous(b,decision,k,Q,size[1])
        raw=encode(torch.cat([old,extra]).cpu().numpy())
        n=len(g)
        for bits in (0,2,4,6):
            p=opacity(raw)
            if not bits&2:
                p[:n]=base
            if not bits&4:
                p[n:]=0
            cloud=g.new_tensor(decode(replace_opacity(raw,p)))
            observed=capture(cloud,k,Q,size,b["px"])
            y[bits+camera]=observed[...,3:5]
        sizes.append(len(extra))
    return torch.stack(y,-2),sizes


@torch.inference_mode()
def build(s):
    if s not in ROOTS or len(ROOTS)!=24:
        raise ValueError("teacher accepts only the internal development partition")
    setup()
    torch.cuda.set_per_process_memory_fraction(.086)
    c,z,k,T,_=source(s)
    size=z.shape[-2:]
    g=torch.tensor(decode(sealed(s,"candidate.sgx").read_bytes()),device="cuda")
    U,old,keep,move=perturb(s,T,g)
    net,h=restore("joint",11)
    path=HOME/s
    path.mkdir(parents=True,exist_ok=True)
    rows=[]
    for v in VERSIONS:
        field=old[keep]if v=="mixed"else g
        poses=T if v=="real"else U
        b,delta=previous(s,v,field,poses,k,size)
        out=predict(net,b,"ungated")
        parts=projection(b,out["layer"],out["pose"],out["old"],out["birth"])
        change=alternatives(parts)
        base=b["render"].float()[...,3:5]
        linear=base[...,None,:]+change
        actual,sizes=render_eight(field,b,out,k,poses,size)
        assert torch.isfinite(actual).all()and torch.isfinite(linear).all()
        # Consume the reference only after all actions and observations have been fixed.
        target=stored(s,"target")
        truth=target["y"].float().cuda()
        good=(truth>=.3)&(truth<=8.)&b["trust"]
        def utility(x):
            values=cost(x[...,0],x[...,1],truth[...,None])
            return ((values[...,:1]-values)/.075).tanh()
        empirical=utility(actual)
        approx=utility(linear)
        measured=allocation(empirical)
        predicted=allocation(approx)
        torch.testing.assert_close(measured.sum(-1),empirical[...,7],atol=.00001,rtol=.00001)
        assert good.any()and (empirical[...,0]==0).all()
        # Bounded changes, rather than absolute real camera measurements, remain on the server.
        record=dict(change=change.clamp(-8.,8.).flatten(-2),exact=empirical,linear=approx)
        digest=dump(path/(v+".pt"),record)
        def error(q):
            return int(q[good].sum())
        for role,key in enumerate(("camera","old","birth")):
            a,e=measured[...,role],predicted[...,role]
            rows.append(dict(scene=s,split="fit"if s in TRAIN else "internal",variant=v,role=key,
                model=h,target=digest,valid=int(good.sum()),new_before=sizes[0],new_after=sizes[1],
                actual_pos=error(a>.045),actual_neg=error(a<-.045),linear_pos=error(e>.045),
                linear_neg=error(e<-.045),hit_pos=error((a>.045)&(e>.045)),hit_neg=error((a<-.045)&(e<-.045)),
                opposite=error(((a>.045)&(e<-.045))|((a<-.045)&(e>.045))),
                mean_abs_error=float((a-e).abs()[good].double().mean()),mean_zero_error=float(a.abs()[good].double().mean()),
                render_change=delta["render_changed"],column_change=delta["previous_changed"]))
        print(s,v,sizes,int(good.sum()),torch.cuda.max_memory_allocated(),flush=True)
    atomic(path/"sealed.json",rows)
    emit.save(STAGE+"_"+s,rows)


def target(s,v):
    assert s in ROOTS and v in VERSIONS
    path=HOME/s
    values=json.loads((path/"sealed.json").read_text())
    item=path/(v+".pt")
    digest=sha(item)
    assert {r["target"]for r in values if r["variant"]==v}=={digest}
    return torch.load(item,weights_only=True,mmap=True,map_location="cpu")


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        build(sys.argv[1])
    else:
        verify_group(ROOT,"countervalue_11",6)
        tasks={s:(set(),"v7_physical_teacher",[s],
            [f"{STAGE}/{s}/"+v+".pt"for v in VERSIONS]+[f"{STAGE}/{s}/sealed.json",f"results/{STAGE}_{s}.csv"])for s in ROOTS}
        run(STAGE,tasks,3)
        emit.save(STAGE,[r for s in ROOTS for r in read(ROOT/f"results/{STAGE}_{s}.csv")])
