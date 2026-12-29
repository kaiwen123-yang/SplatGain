"""Test transfer of the other-view value objective using only the original write streams as features."""
import json
import os
import sys
import torch
from experiments.v7_map import ROOT,setup,queue,score,run,Seal,sha,emit,read,atomic,PRIVATE,MODES
from experiments.v7_partition import PROBES
from experiments.v7_route import sensors
from experiments.v7_views import gather,evidence
from experiments.v7_payoff import make_options,evaluate_action,observed,model,ACTORS
from experiments.v7_future import observation
from experiments.v7_windows import split,dump
from experiments.v7_visits import split as partitions
from experiments.v7_field import admit
from experiments.v5_summary import verify_group
from splatgain.v7_transport import identity,topology,prediction,forward,analytic
from splatgain.v7_remedy import reliability
from splatgain.v5_wire import decode

HOME=ROOT/"transfer_actions"
POLICIES=("fixed","positive","moving","stable")
CONTROLS=("protected","candidate","pooled_evidence","both_halves","analytic_stable","colour")
CASES=("strict","soft","no_move","no_pose","no_tint","only_old","only_new","rank_roll")


def roster(j):
    return ACTORS if j==11 else ("joint","pooled","outer","local")


def names(j):
    order=(*CONTROLS,*(k+"_"+p for k in roster(j)for p in POLICIES),*(CASES if j==11 else ()))
    if len(set(order))!=len(order):
        raise ValueError("the analytic and learned arms must have disjoint file names")
    return order


def context(s,m):
    if s not in PROBES or m not in MODES:
        raise ValueError("no external objects")
    c,z,k,T,base,e,h=sensors(s,m)
    field,pack,meta=gather(s,m)
    f=field.cuda()
    rgb=torch.tensor(c,device=f.device).contiguous()
    d=torch.tensor(z.astype("f")/5000.,device=f.device)
    assert meta["initial"]==h and torch.equal(f[:len(base)],base)
    options,b=make_options(f,pack,rgb,T,k)
    return (None,base,f,None,rgb,d,k,T),pack,meta,options,b


@torch.inference_mode()
def prepare(s,m):
    setup()
    torch.cuda.set_per_process_memory_fraction(.11)
    terms,pack,meta,options,b=context(s,m)
    _,base,f,_,rgb,d,k,T=terms
    # The predictor has always seen two chronological halves, including at transfer.
    # Separate prior occupancy uses actual visit boundaries on the corridor.
    quantities=observation(options,rgb,d,k,T)
    folder=HOME/m/s
    folder.mkdir(exist_ok=True,parents=True)
    digest=dump(folder/"observation.pt",split(quantities))
    info=dict(scene=s,mode=m,tokens=pack["id"].numel(),views=len(T),candidate=len(f),
              new=len(options["field"])-len(f),source=meta["packet"],observed=digest,
              peak=torch.cuda.max_memory_allocated())
    atomic(folder/"seal.json",info)
    print(s,m,info["new"],info["peak"])


def inputs(s,m):
    terms,pack,meta,options,b=context(s,m)
    folder=HOME/m/s
    record=json.loads((folder/"seal.json").read_text())
    assert record["source"]==meta["packet"]and record["observed"]==sha(folder/"observation.pt")
    signals=torch.load(folder/"observation.pt",weights_only=True,map_location="cpu",mmap=True)
    assert set(signals)=={"consequence","allowed"}
    assert torch.equal(signals["allowed"].transpose(0,1).flatten(1,2).cuda(),options["mask"])
    viewpack,history=evidence(s,m)
    assert not set(signals)&set(pack) and not set(viewpack)&set(pack)
    pack=dict(pack,**signals,**{k:t.cpu()for k,t in viewpack.items()})
    _,base,f,_,rgb,d,k,T=terms
    parts=[meta[k]for k in ("base","front","rear","holes")]
    check=reliability(base,f,parts,k,T,d,rgb,partitions(s,len(T)),history)
    return (terms,pack,check),options,b


@torch.inference_mode()
def build(j,s,m):
    from experiments.v7_inner import colors
    setup()
    torch.cuda.set_per_process_memory_fraction(.145)
    names(j)
    sources,options,b=inputs(s,m)
    terms,pack,agreement=sources
    _,base,f,_,rgb,d,k,T=terms
    gate=identity(options)
    addresses=topology(options)
    out=Seal("earned_"+str(j),s,m)
    def put(name,field,h="none",stats=None):
        if stats is None:
            stats=dict(old=0,release=0,front=0,back=0)
        output=out.put(name,field,model=h,**stats)
        print(s,m,j,name,len(output),stats)
    route=ROOT/"route_eval"/m/"maps"/s
    available={r["arm"]:r for r in json.loads((route/"sealed.json").read_text())}
    for name,a in (("protected","protected"),("candidate","enriched")):
        p=route/(a+".sgx")
        assert sha(p)==available[a]["field"]
        put(name,p.read_bytes())
    assert not isinstance(k,str)and len(k)==4 and min(k[:2])>0.
    put("colour",colors(f,base,k,T,d,rgb))
    def act(label,scores,mode,h="none",record=None):
        q,stats=evaluate_action(sources,options,b,gate,addresses,scores,mode,record)
        put(label,q,h,stats)
    evidence=observed(pack)
    current=analytic(evidence,"pool")
    act("pooled_evidence",current,"fixed")
    act("both_halves",analytic(evidence,"worst"),"fixed")
    # A static-pose activation with matching visit regularization and final colour.
    from splatgain.v7_remedy import attenuate
    q,stats=evaluate_action(sources,options,b,gate,addresses,current,"positive",None)
    put("analytic_stable",colors(attenuate(q,base,*agreement,mode="landmark"),base,k,T,d,rgb),stats=stats)
    del q,evidence
    gpu={k:t.cuda()for k,t in pack.items()}
    for kind in roster(j):
        net,h=model.restore(kind,j)
        r,values=forward(net,gpu)
        scores=prediction(values)
        for mode in POLICIES:
            act(kind+"_"+mode,scores,mode,h,r)
        if kind=="joint"and j==11:
            for mode in CASES:
                act(mode,scores,"roll"if mode=="rank_roll"else mode,h,r)
        del net,r,values,scores
    out.finish(names(j))


def prepare_all():
    verify_group(ROOT,"transfer_evidence",38)
    tasks={m+"_"+s:(set(),"v7_payroute",["prepare",s,m],[f"transfer_actions/{m}/{s}/"+v
                 for v in ("seal.json","observation.pt")])for m in MODES for s in PROBES}
    run("transfer_actions",tasks,1)
    emit.save("transfer_actions",[json.loads((HOME/m/s/"seal.json").read_text())
                     for m in MODES for s in PROBES if s not in PRIVATE])


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    if sys.argv[1]=="prepare":
        if len(sys.argv)==2:
            prepare_all()
        else:
            prepare(*sys.argv[2:])
    else:
        j=int(sys.argv[1])
        assert j in (11,29,47)
        stage="earned_"+str(j)
        if sys.argv[2:]:
            task,s,m=sys.argv[2:]
            if task=="build":
                with admit(s):
                    build(j,s,m)
            else:
                assert task=="score"
                score(stage,s,m,names(j))
        else:
            verify_group(ROOT,"transfer_actions",18)
            for k in roster(j):
                model.verify(k,j)
            queue(stage,"v7_payroute",names(j),scenes=PROBES,workers=2,arguments=(str(j),))
