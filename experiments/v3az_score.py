"""Hold the shutter clock fixed while varying the Schur response to sealed hard edits."""
from collections import Counter
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean
import sys
import cv2
import numpy as np
import torch

from experiments.v3az_response import (OUT,ROOT,DEV,PARENT,POLICIES,SEEDS,read,publish,digest,unpack,panel)
from experiments.v3ag_clock import TRACKS
from experiments.v3ad_sensor import source_folder
from experiments.v3af_reference import counts,context,report
from experiments.v3x_export import planes,measured,render,query_list,compare
from splatgain.v3.tum import pairs,verify_track


def sensor(s):
    home=TRACKS["fixed"]
    folder=home/"data"/("rgbd_dataset_freiburg"+s)
    seq=pairs(folder)[0]
    P=verify_track(seq,read(home/f"tracks/{s}.csv"))
    sensor_folder=source_folder(s,4)
    for file in ("rgb.txt","depth.txt"):
        assert digest(sensor_folder/file)==digest(folder/file)
    occupied={json.loads(seq[i][2])["depth"] for i in range(len(seq)) if i%8==0 or i%40==39}
    K=np.array(json.loads(seq[0][2])["K"],dtype=float)
    K[:2,2]-=1.
    K[:2]/=4.
    rows=[]
    planned=0
    for i in range(20,len(seq),40):
        planned+=1
        if i not in P:
            continue
        assert i%8==4 and i%40!=39
        meta=json.loads(seq[i][2])
        assert meta["depth"] not in occupied
        path=sensor_folder/meta["depth"]
        assert path.is_file()
        z=cv2.imread(str(path),-1)
        assert z is not None and z.dtype==np.uint16 and z.shape==(480,640)
        d=z[1::4,1::4].astype("d")/5000.
        rows.append((i,P[i],d))
    assert rows
    h=sha256()
    for i,T,d in rows:
        h.update(np.int64(i).tobytes()+T.astype("<f8").tobytes()+d.astype("<f8").tobytes())
    check=Path(__file__).resolve().parents[1]/"results/v3az/witness_inputs.csv"
    expected,=[r for r in read(check) if r["scene"]==s]
    assert (int(expected["phase"]),int(expected["planned"]),int(expected["available"]),expected["hash"])==(
            20,planned,len(rows),h.hexdigest())
    return rows,K,planned


def validation(data,K,g):
    import gsplat
    poses=torch.from_numpy(np.linalg.inv(np.stack([r[1] for r in data]))).float().cuda()
    calibration=torch.from_numpy(K).float().cuda()
    calibration[:2,2]+=.5
    totals=Counter()
    for j in range(0,len(poses),4):
        group=poses[j:j+4]
        m=len(group)
        image,a,_=gsplat.rasterization(g[:,:3].contiguous(),g[:,3:7].contiguous(),g[:,7:10].contiguous(),
                         g[:,10].contiguous(),g[:,11:].contiguous(),group,
                         calibration[None].expand(m,-1,-1).contiguous(),160,120,packed=False,
                         eps2d=.09/16.,near_plane=.05,render_mode="RGB+ED",
                         backgrounds=group.new_full((m,3),.05))
        output=torch.where(a[:,:,:,0]>=.5,image[:,:,:,3],0.).cpu().numpy()
        for z,(_,_,ref) in zip(output,data[j:j+4],strict=True):
            valid=(ref>=.3)&(ref<=8.)
            err=np.abs(z-ref)
            known=(z>0.)
            totals.update(valid=int(valid.sum()),ok10=int((valid&known&(err<=.10)).sum()),
                          ok2=int((valid&known&(err<=.02)).sum()),miss=int((valid&~known).sum()),
                          clipped=float(np.minimum(np.where(known,err,1.),1.)[valid].sum()))
    return totals


def field(s,r):
    d=ROOT/s/(r["choice"]+"_"+r["seed"])/r["transform"]
    assert digest(d/"field.sg16")==r["map_id"]
    return d,torch.from_numpy(unpack((d/"field.sg16").read_bytes())).cuda()


@torch.inference_mode()
def choose(s):
    records=[q for q in read(OUT/"maps.csv") if q["scene"]==s]
    data,K,planned=sensor(s)
    candidates=[]
    for r in records:
        if not r["response"]:
            continue
        d,g=field(s,r)
        totals=validation(data,K,g)
        candidates.append(dict(scene=s,seed=r["seed"],choice=r["choice"],transform=r["transform"],
                          available=len(data),planned=planned,map_id=r["map_id"],**totals))
    assert len(candidates)==30 and len({q["valid"] for q in candidates})==1
    publish(ROOT/s,"witness",candidates)
    print("sensor check",s,len(data),planned,flush=True)


def decide():
    panel()
    records,choices=[],[]
    for s in DEV:
        rows=read(ROOT/s/"witness.csv")
        assert len(rows)==30
        for seed in SEEDS:
            q=[r for r in rows if int(r["seed"])==seed]
            assert len(q)==10
            # Existing non-query measurements and estimated poses only. A tie
            # favours lower capped error then less pose response, in that order.
            selected=min(q,key=lambda p:(-int(p["ok10"]),float(p["clipped"]),p["transform"],p["choice"]))
            choices.append(dict(**selected,receipt=digest(ROOT/s/"witness.csv")))
        records.extend(rows)
    publish(OUT,"witness",records)
    publish(OUT,"selected",choices)


@torch.inference_mode()
def score(s):
    import os
    os.chdir(TRACKS["fixed"])
    query_list.cache_clear()
    samples=[(i,q,measured(q),context(q.depth.astype("d"))) for i,q in query_list(s) if q.pose is not None]
    selected=read(OUT/"selected.csv")
    outputs=[]
    for r in read(ROOT/s/"closed.csv"):
        d,g=field(s,r)
        model=planes(g)
        if r["transform"]=="stored":
            path=PARENT/"maps"/s/(r["choice"]+"_"+r["seed"])/"views.csv"
            ref={int(q["index"]):q for q in read(path)}
        table=[]
        for i,q,geom,ctx in samples:
            _,z=render(model,q)
            item=compare(geom,z,z)[0]["sg"]
            shape=counts(q.depth.astype("d"),z,ctx,relaxed=False)
            assert item["ok10"]==shape["ok10"]
            if r["transform"]=="stored":
                assert all(int(ref[i][k])==item[k] for k in ("ok10","edge10","valid","miss","close","ok2"))
            table.append(dict(index=i,**item,**{k:v for k,v in shape.items() if k.startswith("r")}))
        publish(d,"depth",table)
        total=Counter()
        for q in table:
            total.update(q)
        total["front"],total["missing"]=total["close"],total["miss"]
        extra={k:v for k,v in report(total).items() if k.startswith("r")}
        pick,=[a for a in selected if a["scene"]==s and a["seed"]==r["seed"]]
        assert pick["receipt"]==digest(ROOT/s/"witness.csv")
        outputs.append(dict(**r,table=digest(d/"depth.csv"),views=len(table),valid=total["valid"],
                            selected=int(pick["map_id"]==r["map_id"] and pick["transform"]==r["transform"]
                                         and pick["choice"]==r["choice"]),
                            ok10=total["ok10"],ok10_pct=100.*total["ok10"]/total["valid"],
                            ok2_pct=100.*total["ok2"]/total["valid"],edge10_pct=100.*total["edge10"]/total["edge"],
                            close_pct=100.*total["close"]/total["valid"],miss_pct=100.*total["miss"]/total["valid"],
                            **extra))
        print(s,r["choice"],r["seed"],r["transform"],outputs[-1]["ok10"],flush=True)
    publish(ROOT/s,"scores",outputs)


KEYS=("ok10_pct","ok2_pct","edge10_pct","close_pct","miss_pct","r3_ok10_pct","r3_side_false_pct","r7_three_shape_pct")


def collect():
    decide()
    rows=[]
    for s in DEV:
        for r in read(ROOT/s/"scores.csv"):
            d=ROOT/s/(r["choice"]+"_"+r["seed"])/r["transform"]
            assert r["table"]==digest(d/"depth.csv")
            rows.append(r)
    assert len(rows)==168 and sum(int(q["views"]) for q in rows)==3402
    group,parts=[],[]
    def summary(tag,choice,t):
        assert len(tag)==12
        group.append(dict(choice=choice,transform=t,**{k:mean(float(r[k]) for r in tag) for k in KEYS}))
    for choice in POLICIES:
        for transform in ("stored","stationary","t000","t025","t050","t075","t100"):
            cohort=[q for q in rows if q["choice"]==choice and q["transform"]==transform]
            summary(cohort,choice,transform)
    summary([q for q in rows if q["selected"]=="1"],"witness","chosen")
    for s in DEV:
        for seed in SEEDS:
            q={(t["choice"],t["transform"]):t for t in rows if t["scene"]==s and int(t["seed"])==seed}
            assert len(q)==14
            for k in KEYS:
                a,b,c,d=[float(q[m,t][k]) for m,t in
                        (("outside","t000"),("joint","t000"),("outside","t100"),("joint","t100"))]
                parts.append(dict(scene=s,seed=seed,metric=k,delta=d-a,
                             choice=.5*(b-a+d-c),response=.5*(c-a+d-b),interaction=d-b-c+a,
                             joint_replay=d-float(q["joint","stored"][k]),
                             outside_replay=a-float(q["outside","stored"][k])))
    publish(OUT,"scores",rows)
    publish(OUT,"summary",group)
    publish(OUT,"parts",parts)
    print("validated",len(rows),len(parts),flush=True)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if sys.argv[1] in ("collect","decide"):
        {"collect":collect,"decide":decide}[sys.argv[1]]()
    else:
        assert sys.argv[2] in DEV
        torch.cuda.set_per_process_memory_fraction(.06)
        {"score":score,"choose":choose}[sys.argv[1]](sys.argv[2])
