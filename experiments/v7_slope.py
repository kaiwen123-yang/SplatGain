"""Real-field interventions with one displaced peak and one contracted principal axis."""
import os
import sys
import json
import time
import torch
from experiments.v7_map import ROOT,setup,run,score,queue,Seal,sha,emit,read,MODES,PRIVATE
from experiments.v7_partition import PROBES
from experiments.v7_route import restore as packet,STORE
from experiments.v7_owner import restore,verify
from experiments.v7_inner import colors
from experiments.v7_views import STORE as VIEWS
from experiments.v5_summary import verify_group
from splatgain.v7_route import evaluate
from splatgain.v7_replenish import camera
from splatgain.v7_write import unpack_record,move,shift_cameras,insert
from splatgain.v7_renew import weight
from splatgain.v7_direction import accumulate,revise

STAGE="slope"
FIXED=("forward","reverse","permute","centered","zero","transverse","weak")
ARMS=("protected","enriched","joint_locked","joint_11",*FIXED,
      "soft","hard","analytic","plain","prior","split","confirmed","newonly","oldonly",
      "coupled","coupled_center","coupled_weak","coupled_care")


def confidence(s,m,f):
    path=VIEWS/m/s
    meta=json.loads((STORE/m/s/"seal.json").read_text())
    info=json.loads((path/"seal.json").read_text())
    assert info["input"]==meta["packet"] and sha(path/"votes.pt")==info["occupancy"]
    votes=torch.load(path/"votes.pt",weights_only=True,map_location=f.device)["visits"].float()
    n=meta["base"]
    part=torch.repeat_interleave(torch.arange(4,device=f.device),f.new_tensor(
           [meta[k]for k in ("base","front","rear","holes")],dtype=torch.long))
    assert len(votes)==len(part)==len(f)
    prior={k:weight(votes,n,part,k,f[:n,10]>0.) for k in ("split","posterior","newonly","oldonly")}
    risk=votes[:n][f[:n,10]>0.]
    prior["reliability"]=torch.exp(-12.*risk[...,5].sum()/risk[...,1].sum().clamp_min(1.))
    return n,prior


def stage(f,ev,r,rgb,d,k,T):
    y=unpack_record(r)
    y["match"]=r["match"]
    V=shift_cameras(T,y["x"])
    u=move(f,r["old"].long(),y,T)
    value=insert(u,y,r["px"].long(),ev[0],V,k,rgb)
    return value,V


@torch.inference_mode()
def build(s,m):
    setup()
    torch.cuda.set_per_process_memory_fraction(.183)
    before=time.monotonic()
    net,digest=restore("joint",11)
    g,f,b,ev,rgb,d,k,T=packet(s,m)
    r=evaluate(net,b)
    del b,net
    n,weights=confidence(s,m,f)
    assert len(g)==n
    out=Seal(STAGE,s,m)
    folder=ROOT/"route_eval"/m/"maps"/s
    previous={q["arm"]:q for q in json.loads((folder/"sealed.json").read_text())}
    records=[]
    def put(label,field,counts=(0,0),tint=True,model=digest):
        if tint:
            field=colors(field,g,k,T,d,rgb)
        result=out.put(label,field,model=model,edits=int(counts[0]),one_side=int(counts[1]))
        print(s,m,label,len(result),int(counts[0]),int(counts[1]),round(time.monotonic()-before,3))
    def solve(base,t,tag,**opts):
        torch.cuda.synchronize()
        t0=time.monotonic()
        coefs,counts=accumulate(base,ev,r,k,t,d,**opts)
        torch.cuda.synchronize()
        rec=dict(scene=s,start=m,policy=tag,seconds=time.monotonic()-t0,points=len(base),
               eligible=int(counts[0]),matched=int(counts[1]),active=int(counts[2]),protected=int(counts[3]),
               peak=torch.cuda.max_memory_allocated())
        records.append(rec)
        print(s,m,tag,rec)
        return coefs
    for tag in ARMS[:4]:
        p=folder/(tag+".sgx")
        assert sha(p)==previous[tag]["field"]
        put(tag,p.read_bytes(),tint=False,model=previous[tag]["model"])
    def attempt(label,base,coefs,mode="forward",*,ridge=.035,limit=None,reduced=False,model=digest):
        mask=None
        if limit is not None:
            mask=limit.clone()
            mask[n:]=1.
        q,x,y=revise(base,coefs,mode=mode,ridge=ridge,mask=mask)
        if limit is not None:
            q[n:,10]*=limit[n:]
        if reduced:
            q=q[:n]
        put(label,q,(x,y),model=model)
    coefs=solve(f,T,"fixed")
    for mode in FIXED:
        attempt(mode,f,coefs,mode=mode)
    attempt("soft",f,coefs,ridge=.005)
    attempt("hard",f,coefs,ridge=.25)
    attempt("prior",f,coefs,reduced=True)
    for key,label in (("split","split"),("posterior","confirmed"),("newonly","newonly"),("oldonly","oldonly")):
        attempt(label,f,coefs,limit=weights[key])
    del coefs
    for tag,kwargs in (("analytic",dict(analytic=True)),("plain",dict(guard=0.,penalty=0.))):
        coefs=solve(f,T,tag,**kwargs)
        attempt(tag,f,coefs,model="none"if tag=="analytic"else digest)
        del coefs
    active,V=stage(f,ev,r,rgb,d,k,T)
    coefs=solve(active,V,"coupled")
    for tag,mode in (("coupled","forward"),("coupled_center","centered"),("coupled_weak","weak")):
        attempt(tag,active,coefs,mode=mode)
    limit=torch.cat([weights["posterior"],weights["reliability"].expand(len(active)-len(f))])
    attempt("coupled_care",active,coefs,limit=limit)
    out.finish(ARMS)
    emit.save("direction_"+m+"_"+s,records)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        task,s,m=sys.argv[1:]
        if task=="build":
            build(s,m)
        else:
            assert task=="score"
            score(STAGE,s,m,ARMS)
    else:
        verify_group(ROOT,"transfer_evidence",38)
        verify_group(ROOT,"route_eval",76)
        verify("joint",11)
        # Lateral footprint tensors for the long streams share the accelerator with training.
        queue(STAGE,"v7_slope",ARMS,scenes=PROBES,workers=1)
        emit.save("direction",[r for m in MODES for s in PROBES if s not in PRIVATE for r in
                  read(ROOT/"results"/("direction_"+m+"_"+s+".csv"))])
