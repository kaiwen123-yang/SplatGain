"""Evaluate the forecast of the final camera response against past training teachers.

This only diagnoses a frozen analytical decision, without fitting a learned policy
or reading a development query. An in-sample training sensor is not a test set.
"""
import sys
import torch
import cv2
from experiments.v3bd_data import (ROOT,OUT,TRAIN,read,publish,digest,signature,stem,load_example,
                                       tensor_id,Envelope,choose)
from experiments.v3ah_fit import material,deliver,teacher,restore
from splatgain.v3bd_predict import coefficient,best,commit

POLICIES=("adaptive","joint")


def transfer(r,device):
    file=stem(r["scene"],r["example"]).with_suffix(".pt")
    assert digest(file)==r["split"]
    return Envelope.load(torch.load(file,map_location="cpu",weights_only=True),device)


@torch.no_grad()
def run(s):
    assert s in TRAIN
    model,sha=restore("joint",11)
    source=signature()
    rows=[]
    for r in read(OUT/"examples.csv"):
        if r["scene"]!=s:
            continue
        assert source==r["operator"]
        data=load_example(r)
        src,base,features=material(data,"cuda")
        b=transfer(r,"cuda")
        for policy in POLICIES:
            if policy=="adaptive":
                x,act,t=choose(base,b,"adaptive")
                assert tensor_id(act)==r["all_actions"]
            else:
                with torch.autocast("cuda",torch.bfloat16):
                    x,act,_=model(base,features,hard=True,temperature=.4)
            p,h,*_=coefficient(b,act)
            guess=best(p,h)
            # All choices close before an unused training sensor is accessed.
            target={k:v.cuda() for k,v in data["target"].items()}
            for tag,strength in [("off",0.),("half",.5),("on",1.),("forecast",float(guess))]:
                opt=commit(base,act,strength)
                g,_=deliver(src,opt,act.flatten())
                loss,obs=teacher(g,target,src.data.K)
                record=dict(scene=s,example=r["example"],policy=policy,experiment=tag,response=strength,
                       predicted=float(guess),slope=float(p),curvature=float(h),change=float(p*strength+.5*h*strength**2),
                       loss=float(loss),good=float(obs[0]),precise=float(obs[1]),future=float(obs[3]),
                       code=source,action=tensor_id(act),model=sha if policy=="joint" else "")
                rows.append(record)
        if len(rows)%64==0:print(s,len(rows),flush=True)
    assert len(rows)==384
    publish(ROOT/"inputs"/s,"diagnose",rows)


def collect():
    rows=[]
    for s in TRAIN:
        group=read(ROOT/"inputs"/s/"diagnose.csv")
        assert len(group)==384
        for j in range(48):
            for a in POLICIES:
                samples=[q for q in group if q["example"]==str(j) and q["policy"]==a]
                assert [r["experiment"] for r in samples]==["off","half","on","forecast"]
                assert len({r["action"] for r in samples})==1
                assert float(samples[-1]["change"])<=min(float(q["change"]) for q in samples)+1.e-5
        rows+=group
    publish(OUT,"training_probe",rows)
    print("training probes",len(rows),flush=True)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if sys.argv[1]=="collect":
        collect()
    else:
        torch.cuda.set_per_process_memory_fraction(.07)
        run(sys.argv[1])
