"""Require the two measured sides in other cameras. Compare and deliver maps, never mix scores."""
import sys
import os
import json
import numpy as np
import torch
from unittest.mock import patch
from experiments.v4_queue import sha,ROOT,atomic,run
from experiments.v4_sources import preload,read
from experiments.v5_data import BANK,DEV,PRIVATE
from experiments.v5_packets import inputs
from experiments.v5_recheck import reference
from experiments.v6_surface import home,FAMILIES
from experiments import v5_score as scoring,v4_controls as emit
from splatgain.v5_wire import encode,decode
from splatgain.v3x_compact import unpack
from splatgain.v6_section import sample,restrict
from splatgain.v6_budget import evidence

DEST=ROOT/"agree"
ARMS=("safe","once","twice","soft","fill","axis","prioronly","accepted","check")
CANDIDATES=("safe","twice","soft","fill","axis")


def replay(g,z,k,T):
    """Fixed subset of the already used writing cameras. No held-out depth in selection."""
    from experiments.v3w_quality import planes
    import gsplat
    cloud=planes(g)
    h,w=z.shape[1:]
    K=g.new_tensor([[k[0],0,k[2]+.5],[0,k[1],k[3]+.5],[0,0,1.]])
    V=g.new_tensor(np.linalg.inv(T[::3]))
    ref=g.new_tensor(z[::3].astype("f")/5000.)
    totals=torch.zeros(5,device="cuda",dtype=torch.long)
    for start in range(0,len(V),4):
        v=V[start:start+4]
        truth=ref[start:start+4]
        img,a,_=gsplat.rasterization(*cloud[:5],v,K[None].repeat(len(v),1,1),w,h,
                       packed=False,eps2d=.09,near_plane=.05,render_mode="RGB+ED")
        valid=(truth>=.30)&(truth<=8)
        present=(a[...,0]>=.5)&valid
        delta=img[...,3]-truth
        totals+=torch.stack([q.sum()for q in (valid,present,present&(delta.abs()<=.1),
                             present&(delta.abs()<=.02),present&(delta<-.10))])
    return tuple(totals.tolist())


def choose(results,names):
    n,seen,hit,precise,near=results[names[0]]
    assert n>0 and all(results[k][0]==n for k in names)
    admitted=[k for k in names if results[k][2]>=hit and results[k][4]<=near
              and results[k][1]>=seen-.0001*n]
    return max(admitted,key=lambda k:results[k][2]+.25*results[k][3])


@torch.inference_mode()
def build(s,mode):
    preload()
    torch.cuda.set_per_process_memory_fraction(.15)
    origin=reference(s,mode)
    d=home(mode)/"maps"/s
    rec,=[r for r in json.loads((d/"sealed.json").read_text())if r["arm"]=="safe"]
    assert rec["field"]==sha(d/"safe.sgx") and rec["source"]==sha(origin)
    c,z,k,T,_=inputs(BANK/s)
    if mode=="prior":
        T=np.fromfile(origin.parent/"poses.f32","<f4").reshape(-1,4,4).astype("d")
    target=DEST/mode/"maps"/s
    target.mkdir(parents=True,exist_ok=True)
    blobs={"safe":(d/"safe.sgx").read_bytes()}
    g=torch.tensor(decode(blobs["safe"]),device="cuda")
    analytic=torch.tensor(unpack(origin.read_bytes()),device="cuda")
    def store(a,p,extra):
        blobs[a]=encode(torch.cat([p,extra]).cpu().numpy())
    for votes in (1,2):
        extra,flank=sample(c,z,k,T,confirm=votes)
        stat=evidence(g,flank,k,T)
        adjusted=restrict(g,stat,1.3)
        store("twice"if votes==2 else "once",adjusted,extra)
    store("fill",g,extra)
    store("soft",restrict(g,stat,.4),extra)
    store("axis",adjusted,extra[:0])
    store("prioronly",restrict(analytic,evidence(analytic,flank,k,T),1.3),extra)
    blobs["check"]=encode(analytic.cpu().numpy())
    checks={a:replay(torch.tensor(decode(blobs[a]),device="cuda"),z,k,T) for a in CANDIDATES}
    chosen=choose(checks,CANDIDATES)
    blobs["accepted"]=blobs[chosen]
    entries=[]
    for a in ARMS:
        file=target/(a+".sgx")
        file.write_bytes(blobs[a])
        values=checks.get(chosen if a=="accepted"else a,(-1,)*5)
        entries.append(dict(scene=s,arm=a,selected=chosen if a=="accepted" else a,source=sha(origin),
                   field=sha(file),points=(len(blobs[a])-72)//20,bytes=len(blobs[a]),
                   valid=values[0],seen=values[1],ok10=values[2],ok2=values[3],near=values[4]))
    atomic(target/"sealed.json",entries)
    print(s,mode,chosen,len(extra))


def score(s,mode):
    d=DEST/mode
    (d/"results").mkdir(exist_ok=True)
    with patch.multiple(scoring,MAPS=d/"maps",BANK=home(mode)/"inputs",ARMS=ARMS,
                        ALL=("compact",*ARMS)),patch.object(emit,"ROOT",d):
        scoring.score(s)
    rows={q["arm"]:q for q in read(d/"results"/("panel_"+s+".csv"))}
    seal=json.loads((d/"maps"/s/"sealed.json").read_text())
    r,=[q for q in seal if q["arm"]=="accepted"]
    other=rows[r["selected"]]
    assert all(rows["accepted"][k]==other[k]for k in ("ok10","miss","close","obj3_hit","obj7_hit","sse"))
    for q in read(home(mode)/"results"/("panel_"+s+".csv")):
        if q["arm"] in ("compact","safe"):
            assert rows[q["arm"]]["sse"]==q["sse"]


def queue():
    from experiments.v5_summary import verify_group
    verify_group(ROOT,"surface",76)
    jobs={f"make_{m}_{s}":(set(),"v6_agree",["build",s,m],[f"agree/{m}/maps/{s}/sealed.json"])
          for m in FAMILIES for s in DEV}
    deps=set(jobs)
    for m in FAMILIES:
        for s in DEV:
            jobs[f"score_{m}_{s}"]=(deps,"v6_agree",["score",s,m],[f"agree/{m}/results/panel_{s}.csv"])
    run("agree",jobs,6)
    for m in FAMILIES:
        rows=[]; meta=[]
        for s in DEV:
            folder=DEST/m/"maps"/s
            items=json.loads((folder/"sealed.json").read_text())
            assert all(sha(folder/(r["arm"]+".sgx"))==r["field"]for r in items)
            if s not in PRIVATE:
                meta+=items
            rows+=read(DEST/m/"results"/("panel_"+s+".csv"))
        emit.save(m+"_agree",rows)
        emit.save(m+"_actions",meta)


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    if sys.argv[1:]:
        {"build":build,"score":score}[sys.argv[1]](*sys.argv[2:])
    else:
        queue()
