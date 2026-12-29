"""Read the same motion estimates against selected vs other writes. Preserve original bytes for colour-only."""
import json
import sys
import os
import hashlib
import torch
import numpy as np
from experiments.v7_map import ROOT,source,setup,Seal,score,read,sha,emit,MODES,run
from experiments.v7_visits import split
from experiments.v7_real_packets import selection
from experiments.v7_return_watch_check import SCENES,ARMS,STAGE,ORIGINS
from splatgain.v7_keep_old import price,restore,plans
from splatgain.v7_replenish import camera
from splatgain.v7_observe import render
from splatgain.v5_wire import encode,decode,TYPE


def donors(s,m):
    p=ROOT/"return_quality"/m/"maps"/s
    rec=ROOT/"receipts"/f"return_quality_map_{m}_{s}.json"
    q=json.loads(rec.read_text())
    assert q["exit"]==0 and q["outputs"][str((p/"sealed.json").relative_to(ROOT))]==sha(p/"sealed.json")
    fields={r["arm"]:r["field"]for r in json.loads((p/"sealed.json").read_text())}
    result={}
    for a in ORIGINS:
        file=p/(a+".sgx")
        assert sha(file)==fields[a]
        result[a]=file.read_bytes()
    return result


def observe(name,g,k,T,d,c,sel):
    K,V=camera(k,T,g)
    shape=d.shape[-2:]
    rows=[]
    for j in range(0,len(T),3):
        sl=slice(j,j+3)
        img,alpha,meta=render(g,V[sl],K,*shape)
        valid=(d[sl]>=.30)&(d[sl]<=8.)
        ok=(alpha[...,0]>=.5)&valid
        err=img[...,3]-d[sl]
        rgb=(img[...,:3]-c[sl].float()/255.).abs().mean(-1)
        items=(valid,ok&(err.abs()<=.1),ok&(err.abs()<=.02),valid&~ok,ok&(err<-.10),ok&(err>.10),valid*rgb)
        rows.append(torch.stack([a.sum((1,2),dtype=torch.float64)for a in items],1))
        del meta
    values=torch.cat(rows).cpu().numpy()
    results=[]
    for key,active in (("selected",sel),("rest",~sel)):
        counts=values[active].sum(0)
        results.append(dict(arm=name,part=key,writes=int(active.sum()),valid=int(counts[0]),
               ok10=int(counts[1]),ok2=int(counts[2]),miss=int(counts[3]),close=int(counts[4]),
               distant=int(counts[5]),rgb_l1=counts[6]/counts[0]))
    return results


def tint(before,proposal):
    code=bytearray(before[:-32])
    t=np.frombuffer(code,TYPE,offset=40)
    new=np.frombuffer(proposal,TYPE,count=len(t),offset=40)
    t["rgba"][:,1:]=new["rgba"][:,1:]
    return bytes(code)+hashlib.sha256(code).digest()


@torch.inference_mode()
def build(s,m):
    setup()
    torch.cuda.set_per_process_memory_fraction(.115)
    c,z,k,T,_=source(s,m)
    sel=np.zeros(len(T),dtype=bool)
    sel[selection(split(s,len(T)))]=True
    d=torch.tensor(z.astype("f")/5000.,device="cuda")
    rgb=torch.tensor(c,device=d.device)
    data=donors(s,m)
    output=Seal(STAGE,s,m)
    start=d.new_tensor(decode(data["joint_empty"]))
    end=d.new_tensor(decode(data["joint_finish"]))
    n=len(start)
    # Source-only evidence at the other times. No object references, masks or query frames.
    keep=~sel
    null=d.new_zeros(1,1,1,14).expand(int(keep.sum()),*d.shape[1:],14)
    v=price(start,end,k,T[keep],d[keep],null)
    prior=plans(v,n)
    gain=v[...,1]+.3*v[...,3]
    harm=v[...,0]+.3*v[...,2]
    useful=(gain.sum(0)>2.*harm.sum(0))&(gain.sum(0)>.05)
    consistent=(gain>=harm).all(0)&useful
    certainty=((gain+.05)/(gain+3.*harm+.05)).amin(0)
    weight=certainty*consistent
    roll=weight.clone()
    for cut in (slice(None,n),slice(n,None)):
        roll[cut]=weight[cut].roll(317)
    gate=dict(guard=prior["guard"],bilateral=prior["shared"],earned=weight,roll=roll,
              small=.25*weight,measured=useful.float(),old=weight*(torch.arange(len(end),device=d.device)<n))
    data["appearance"]=tint(data["joint_empty"],data["joint_finish"])
    for name,value in gate.items():
        data[name]=encode(restore(start,end,value).cpu().numpy())
    rows=[]
    for name in ARMS:
        raw=data[name]
        output.put(name,raw,weight=float(gate[name].double().sum())if name in gate else 0.)
        stats=observe(name,d.new_tensor(decode(raw)),k,T,d,rgb,sel)
        rows.extend(dict(scene=s,mode=m,**q)for q in stats)
        print(s,m,name,torch.cuda.max_memory_allocated(),flush=True)
    output.finish(ARMS)
    emit.save(f"{STAGE}_write_{m}_{s}",rows)


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)>1:
        job,s,m=sys.argv[1:]
        assert s in SCENES and m in MODES and job in ("build","score")
        if job=="build":
            build(s,m)
        else:
            score(STAGE,s,m,ARMS)
    else:
        tasks={f"build_{m}_{s}":(set(),"v7_return_watch",["build",s,m],
            [f"{STAGE}/{m}/maps/{s}/sealed.json",f"results/{STAGE}_write_{m}_{s}.csv"])for m in MODES for s in SCENES}
        run(STAGE+"_build",tasks,3)
        emit.save(STAGE+"_write",[r for m in MODES for s in SCENES for r in read(ROOT/f"results/{STAGE}_write_{m}_{s}.csv")])
        tasks={f"score_{m}_{s}":(set(),"v7_return_watch",["score",s,m],[f"{STAGE}/{m}/results/panel_{s}.csv"])
               for m in MODES for s in SCENES}
        run(STAGE+"_score",tasks,3)
        emit.save(STAGE+"_read",[dict(mode=m,**r)for m in MODES for s in SCENES
                        for r in read(ROOT/STAGE/m/f"results/panel_{s}.csv")])
