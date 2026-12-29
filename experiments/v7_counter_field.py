"""Deliver untouched slot controls, hard and continuous births, and an older writer, on matched scenes."""
import hashlib
import sys
import torch
from experiments.v7_counter_grid import ARMS,ACTORS,SWITCHES,stage
from experiments.v7_countervalue import restore,verify,KINDS
from experiments.v7_field_runner import launch,location
from experiments.v7_map import setup,emit,Seal,ROOT
from experiments.v5_summary import verify_group
from experiments.v7_observed_field import (Collector,observation,augment,packet,calibrated,anchors,
        fitted,covered,amend,shift,sensors,SCENES,decode,MEASURE)
from splatgain.v7_countercommit import commit,audit
from splatgain.v7_lock import opacity


@torch.inference_mode()
def predict(net,b,variant):
    f,p,n=b["px"].shape
    assert n==64 and p==96
    def prepare(k,v):
        if k in ("correction","links","curvature"):
            return v.repeat_interleave(3,dim=0)
        return v.reshape(f*3,32,*v.shape[2:])
    data={k:prepare(k,b[k])for k in MEASURE}
    items=[]
    for i in range(0,3*f,5):
        with torch.autocast("cuda",dtype=torch.bfloat16):
            u=net({k:v[i:i+5]for k,v in data.items()},variant)
        items.append({k:u[k].float()for k in ("pose","old","birth","layer","cause","shares","factors")})
    out={k:torch.cat([q[k]for q in items])for k in items[0]}
    out["pose"]=out["pose"].reshape(f,3,6).median(1).values
    for key in ("old","birth","layer","cause","shares","factors"):
        u=out[key]
        out[key]=u.reshape(f,p,*u.shape[2:])
    assert all(t.isfinite().all()for t in out.values())
    return out


@torch.inference_mode()
def build(s,j):
    setup()
    torch.cuda.set_per_process_memory_fraction(.097)
    d,rgb,k,T,g,base,raw=sensors(s)
    uid=hashlib.sha256(raw).hexdigest()
    tag=stage(j)
    sink=Seal(tag,s,"direct")if s in SCENES else Collector(location(tag,s),s,uid)
    b=augment(packet(s,"write"),observation(s,"real"))
    h,w=d.shape[-2:]
    evidence=anchors(g,k,T,d)
    rows=[]
    def save(name,code,digest="none",rates=None):
        sink.put(name,code)
        x=opacity(raw)
        y=opacity(code)
        if name=="protected":
            x=y.copy()
        if rates is None:
            rates=[0.]*6
        v=y[:len(x)]
        rows.append(dict(scene=s,arm=name,seed=j,model=digest,points=len(decode(code)),
            lower=int((v<x).sum()),raised=int((v>x).sum()),born=int((y[len(x):]>0).sum()),
            volume=int(abs(v.astype(int)-x).sum())+int(y[len(x):].sum()),sha=hashlib.sha256(code).hexdigest(),
            **dict(zip(("camera","old","birth","w_camera","w_old","w_birth"),rates,strict=True))))
    save("protected",base)
    save("candidate",raw)
    for kind in ACTORS:
        net,hsh=restore(kind,j)
        for variant in (("live",*SWITCHES)if kind=="joint"else ("live",)):
            prediction=predict(net,b,variant)
            rates=torch.cat([prediction[k].mean((0,1,2))for k in ("shares","factors")]).tolist()
            blobs=commit(raw,g,b,prediction,k,T,h,w,controls=variant=="live")
            if variant!="live":
                save("joint_test_"+variant,blobs,hsh,rates)
                continue
            audit(blobs,len(g))
            for name,x in blobs.items():
                save(kind+"_"+name,x,hsh,rates)
            P=shift(T,prediction["pose"])
            q,_,_=fitted(g,b,calibrated(prediction),P,k,h,w,evidence,"open")
            save(kind+"_calibrated",amend(raw,q),hsh,rates)
            save(kind+"_guard",covered(raw,g,q,k,T,d),hsh,rates)
        print(j,s,kind,torch.cuda.max_memory_allocated(),flush=True)
        del net
    sink.finish(ARMS)
    index={r["arm"]:r for r in rows}
    emit.save(tag+"_edits_"+s,[index[a]for a in ARMS])


if __name__=="__main__":
    j=int(sys.argv[1])
    assert ACTORS==KINDS
    if len(sys.argv)==2:
        verify_group(ROOT,f"countervalue_{j}",len(ACTORS))
        for k in ACTORS:
            verify(k,j)
    launch("v7_counter_field",stage(j),ARMS,lambda s:build(s,j),f"interaction_field_{j}",parameters=(str(j),))
