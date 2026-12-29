"""J evaluation only on calibration/development objects. No interface to the registered held split."""
import os
import json
import sys
import torch
from experiments import v7_consequence as model
from experiments.v7_future import tensors
from experiments.v7_owner import VALID,SEEDS
from experiments.v7_map import ROOT,setup,run,emit,read,atomic,sha
from experiments.v7_scanbank import sealed,HERE
from experiments.v7_interpret import load_object
from experiments.v7_inner import Collector,colors,assess,probes,clouds
from experiments.v7_inner_check import validate_scores
from experiments.v5_summary import verify_group
from splatgain.v7_effectbank import bank,samples
from splatgain.v7_transport import forward,analytic,prediction,identity,topology,resolve
from splatgain.v7_remedy import displacement,attenuate,shift_cameras

DEST=HERE/"payoff"
ACTORS=(*model.KINDS,"local")
MODES=("fixed","positive","moving","stable")
CHECKS=("no_feedback","no_evidence","shuffle_evidence","uniform","rank_roll","soft","strict",
        "only_old","only_new","release","reinforce","no_pose","no_move","no_tint")
REFERENCE=("pool","worst","best")
ARMS=("protected","candidate","tint",*(f"{b}_{a}"for b in REFERENCE for a in ("fixed","positive")),
      *(f"{k}_{a}"for k in ACTORS for a in MODES),*CHECKS)


def make_options(f,pack,rgb,T,k):
    b={name:pack[name].transpose(0,1).flatten(1,2).contiguous().to(f.device)
          for name in ("id","px","match","available","proposal","measured")}
    return bank(f,b,rgb,T,k),b


def shifted(options,b,record,rgb,k,T,mode):
    V=T if mode=="no_pose"else shift_cameras(T,record["pose"].float())
    moved=options["field"][:options["n"]].clone()
    if mode!="no_move":
        moved[:,:3]+=displacement(moved,record)
    birth,_,mask=samples(b,rgb,V,k)
    assert torch.equal(mask,options["mask"][...,2:])
    return dict(options,field=torch.cat([moved,birth])),V


def evaluate_action(sources,options,b,lookup,sites,score,mode,record):
    (_,base,f,ev,rgb,d,k,T),pack,agreement=sources
    if mode in ("moving","stable","no_pose","no_move","no_tint"):
        subset,V=shifted(options,b,record,rgb,k,T,mode)
        q,stats=resolve(subset,lookup,sites,score,mode="positive")
        if mode=="stable":
            q=attenuate(q,base,*agreement,mode="landmark")
        if mode!="no_tint":
            q=colors(q,base,k,V,d,rgb)
    else:
        q,stats=resolve(options,lookup,sites,score,mode=mode)
    return q,stats


def observed(pack):
    return pack["consequence"].transpose(0,1).flatten(1,2).contiguous().float().cuda()


@torch.inference_mode()
def build(s,j):
    if s not in VALID or j not in SEEDS:
        raise ValueError("calibration only")
    setup()
    torch.cuda.set_per_process_memory_fraction(.12)
    terms,pack,agreement=load_object(s)
    pack.update(tensors(s,"real",False))
    sources=(terms,pack,agreement)
    raw,base,f,ev,rgb,d,k,T=terms
    options,b=make_options(f,pack,rgb,T,k)
    assert torch.equal(options["mask"],pack["allowed"].transpose(0,1).flatten(1,2).cuda())
    lookup=identity(options)
    sites=topology(options)
    output=DEST/str(j)/s
    collector=Collector(output,s,sha(sealed(s,"field.pt")))
    info=[]
    def put(name,field,code="none",stats=None):
        collector.put(name,field,code)
        item=dict(old=0,release=0,front=0,back=0)if stats is None else stats
        info.append(dict(scene=s,seed=j,arm=name,**item))
    put("protected",raw)
    put("candidate",sealed(s,"candidate.sgx").read_bytes())
    put("tint",colors(f,base,k,T,d,rgb))
    def act(name,values,mode="positive",code="none",r=None):
        q,t=evaluate_action(sources,options,b,lookup,sites,values,mode,r)
        put(name,q,code,t)
    evidence=observed(pack)
    for method in REFERENCE:
        value=analytic(evidence,method)
        for tag in ("fixed","positive"):
            act(method+"_"+tag,value,tag)
    for kind in ACTORS:
        net,h=model.restore(kind,j)
        r,forecast=forward(net,pack)
        score=prediction(forecast)
        for group in MODES:
            act(kind+"_"+group,score,group,h,r)
        if kind=="joint":
            for tag,variant in (("no_feedback","mute"),("no_evidence","zero_offer"),
                                  ("shuffle_evidence","wrong_offer"),("uniform","uniform")):
                _,other=forward(net,pack,variant)
                act(tag,prediction(other),"positive",h)
            for name in CHECKS[4:]:
                act(name,score,"roll"if name=="rank_roll"else name,h,r)
        del net,r,forecast,score
    collector.finish(ARMS)
    atomic(output/"counts.json",info)


def evaluate(s,j):
    if s not in VALID:
        raise ValueError("calibration only")
    setup()
    torch.cuda.set_per_process_memory_fraction(.11)
    p=DEST/str(j)/s
    records=json.loads((p/"sealed.json").read_text())
    assert tuple(r["arm"]for r in records)==ARMS
    rows=assess(s,list(probes(s)),clouds(p,records))
    emit.save(f"payoff_{j}_{s}",rows)


def queue(j):
    verify_group(ROOT,"other_view",6)
    for k in ACTORS:
        model.verify(k,j)
    tasks={s:(set(),"v7_payoff",[str(j),"build",s],[f"object_study/payoff/{j}/{s}/"+name
             for name in ("sealed.json","counts.json")])for s in VALID}
    first=set(tasks)
    tasks.update({"test_"+s:(first,"v7_payoff",[str(j),"measure",s],[f"results/payoff_{j}_{s}.csv"])
                  for s in VALID})
    run("payoff_"+str(j),tasks,2)
    fields=[]
    for s in VALID:
        p=DEST/str(j)/s
        by={r["arm"]:r for r in json.loads((p/"counts.json").read_text())}
        for rec in json.loads((p/"sealed.json").read_text()):
            a=rec["arm"]
            assert rec["field"]==sha(p/(a+".sgx"))
            fields.append(dict(rec,**by[a]))
    emit.save(f"payoff_{j}_maps",fields)
    result=[r for s in VALID for r in read(ROOT/f"results/payoff_{j}_{s}.csv")]
    validate_scores(result,VALID,ARMS)
    emit.save(f"payoff_{j}_scores",result)


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    j=int(sys.argv[1])
    assert j in SEEDS
    if sys.argv[2:]:
        cmd,s=sys.argv[2:]
        {"build":build,"measure":evaluate}[cmd](s,j)
    else:
        queue(j)
