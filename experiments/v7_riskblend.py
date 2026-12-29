"""Allocated visibility between two complete, already trained maps. Offline stress experiment only."""
import sys
import os
import json
import torch
from experiments.v7_map import setup,score,Seal,queue,ROOT,sha,emit,read
from experiments.v7_aperture_packet import sensors,packet,SCENES
from experiments.v7_aperture_fit import restore
from experiments.v7_assay import run_panel
from experiments.v7_peel import load
from experiments.v5_summary import verify_group
from splatgain.v7_riskblend import coordinate_map,commit,prepare,solve
from splatgain.v7_aperture_action import predict,probability
from splatgain.v5_wire import decode

STAGE="riskblend"
CASES=("half","strict","cross","clear","neural","conflict","shift","shuffled","uniform","anchored","prefer_rear")
WAYS=("linear","thick","binary","travel")
ARMS=("rgbd","strict","left","right",*(k+"_"+t for k in CASES for t in WAYS))


def original(s,m):
    folder=ROOT/"reveal/direct/maps"/s
    records=json.loads((folder/"sealed.json").read_text())
    rec,=[t for t in records if t["arm"]==m+"_288"]
    f=folder/(m+"_288.sgx")
    assert sha(f)==rec["field"]
    return f.read_bytes()


def move(lo,hi,x):
    n=len(x)
    weight=x[:,None]
    assert lo.shape==hi.shape==(n,14)and torch.equal(lo[:,3:7],hi[:,3:7])
    q=lo.clone()
    q[:,:3]=torch.lerp(lo[:,:3],hi[:,:3],weight)
    q[:,7:10]=torch.exp(torch.lerp(lo[:,7:10].log(),hi[:,7:10].log(),weight))
    q[:,10:]=torch.lerp(lo[:,10:],hi[:,10:],weight)
    return q


@torch.inference_mode()
def build(s):
    setup()
    torch.cuda.set_per_process_memory_fraction(.092)
    sink=Seal(STAGE,s,"direct")
    d,rgb,k,T,_,_,_=sensors(s)
    a=original(s,"rgbd")
    b=original(s,"strict")
    sink.put("rgbd",a)
    sink.put("strict",b)
    A=torch.tensor(decode(a),device=d.device)
    B=torch.tensor(decode(b),device=d.device)
    code,cloud=coordinate_map(A,B)
    n=len(A)
    sink.put("left",commit(code,cloud,A.new_zeros(n),"linear"))
    sink.put("right",commit(code,cloud,A.new_ones(n),"linear"))
    ev=load(s)
    rays=packet(s,"write")
    model,h=restore("joint",11)
    posterior=predict(model,rays)
    _,_,rear=probability(rays,posterior)
    kmap=d.new_full(d.shape,-1.)
    kmap.flatten(1).scatter_(1,rays["px"].long().flatten(1),rear.flatten(1))
    del rays,model,posterior
    problem=prepare(cloud,k,T,d,rgb,ev,kmap)
    legal=problem["kept"]
    stats=[]
    keep={}
    for name in CASES:
        q=0.
        end=start=0.
        choice=-1
        if name=="half":
            x=d.new_full((n,),.5)
        elif name=="shuffled":
            x=keep["strict"].roll(1103)
        elif name=="uniform":
            x=keep["strict"].mean().expand(n)
        else:
            mode=name if name not in ("anchored","prefer_rear")else "strict"
            q={"anchored":.10,"prefer_rear":.90}.get(name,.50)
            x,choice,start,end=solve(problem,mode,prior=q)
        keep[name]=x
        stats.append(dict(scene=s,arm=name,initial=q,left=len(A),samples=len(legal),usable=int(legal.sum()),
                 opening=choice,prior_cost=start,cost=end,dose=float(x.double().sum()),hard=int((x>.5).sum())))
        for way in WAYS:
            field=move(A,B,x)if way=="travel"else commit(code,cloud,x,way)
            sink.put(name+"_"+way,field)
        print(s,name,choice,start,end,float(x.mean()),flush=True)
    sink.finish(ARMS)
    emit.save("risk_cost_"+s,stats)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        task,s,m=sys.argv[1:]
        assert s in SCENES and m=="direct"and task in ("build","score")
        if task=="build":
            build(s)
        else:
            score(STAGE,s,m,ARMS)
    else:
        verify_group(ROOT,"reveal",12)
        verify_group(ROOT,"registration_inputs",8)
        queue(STAGE,"v7_riskblend",ARMS,scenes=SCENES,modes=("direct",),workers=1)
        emit.save("risk_cost",[q for s in SCENES for q in read(ROOT/f"results/risk_cost_{s}.csv")])
        run_panel(STAGE,("direct",))
