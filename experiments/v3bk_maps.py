"""Paired, equal-sensor system readouts after landmark adjustment. Not a speed trial."""
from pathlib import Path
import json
import os
import sys
import time
from collections import Counter
from statistics import mean
from unittest.mock import patch
import subprocess
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.v3bk_fit import DEV,ROOT,OUT,PRIOR,PANEL,MODES,where,read,publish,digest
from experiments.v3aw_clock import command,check_output,recipe
from experiments.v3ap_clock import PROGRAM,METHODS
from experiments.v3af_clock import EXTERNAL,CONFIG,PARAMS,clock
from splatgain.v3x_compact import unpack

ARMS=("go","compact","au4","plain4","pool4","mute4")
KEYS=("ok2_pct","ok10_pct","edge10_pct","mae_cm","miss_pct","close_pct","distant_pct",
      "psnr","ssim","lpips","r3_ok10_pct","r3_side_false_pct","r3_three_shape_pct","r7_three_shape_pct")


def artifact(p,a):
    if a=="go":
        cloud,=(p/"goRun/gs/merged").glob("*/point_cloud.ply")
        return cloud
    return p/"field.sg16" if a=="compact" else p/"return/field.sg16"


def go(s,m,frame,room,info):
    from experiments.eth_audit import compare
    folder=EXTERNAL/"external"/s
    assert digest(folder/"config"/CONFIG)==PARAMS
    if not (room/"stdout.log").exists():
        with patch.object(clock,"SMOOTH",EXTERNAL):
            cmd,root,env=clock.command(s,"go",room)
        assert cmd[-2]==folder/"mav0"
        cmd[-2]=frame
        with (room/"stdout.log").open("xb") as f:
            subprocess.run(cmd,stdout=f,stderr=f,cwd=root,env=env,check=True)
    assert "SG8 DROP" not in (room/"stdout.log").read_text(errors="replace")
    with patch.object(clock,"SMOOTH",ROOT/m):
        meta=clock.external(s,room)
    flag,=read(room/"verified.csv")
    assert int(flag["keyframes"])==meta["writes"]==int(info["writes"])
    r=compare(frame/"gt_trajectory.csv",room/"goRun/gt_trajectory.csv-gs.csv")
    assert r["rows"]==meta["writes"] and max(r["max_m"],r["max_rad"])<1.e-6
    publish(room,"observed",[dict(scene=s,mode=m,**r)])
    return meta,clock.BINARY


def build(s,m,part):
    import hashlib
    from experiments.v3ad_baseline import files
    loc=where(s,m)
    q,=[q for q in read(OUT/"tracks.csv") if (q["scene"],q["mode"])==(s,m)]
    frame=loc/"mav0"
    assert q["camera"]==digest(frame/"gt_trajectory.csv") and q["track"]==digest(loc/"full.npz")
    images,serial=files(frame)
    assert len(images)==int(q["writes"]) and serial==q["sensor"]
    for a in (ARMS[:1] if part=="outside" else ARMS[1:]):
        p=loc/a
        p.mkdir(exist_ok=True)
        if (p/"complete.csv").is_file():
            continue
        t=time.perf_counter()
        if a=="go":
            out,binary=go(s,m,frame,p,q)
        else:
            if a=="compact":
                h,v,c,b=METHODS[a]
                cmd=[PROGRAM,"--input",frame,"--out",p/"field.sg16","--stride",str(h),"--steps",str(v),
                     "--visibility",c,"--consensus",b]
            else:
                cmd=command(a,frame,p/"return")
            binary=digest(cmd[0])
            if not (p/"stdout.log").exists():
                run=subprocess.check_output(cmd)
                (p/"stdout.log").write_bytes(run)
            out=json.loads((p/"stdout.log").read_text())
            if a=="compact":
                assert out["camera_csv"]==q["camera"] and out["consensus_steps"]==3 and out["visibility_steps"]==6
            else:
                check_output(a,out,p,q,frame)
                assert digest(recipe(a)[0])==out["model"]
        elapsed=time.perf_counter()-t
        assert out["map_id"]==digest(artifact(p,a)) and out["sensor"]==q["sensor"]
        assert out["writes"]==int(q["writes"])
        r=dict(scene=s,mode=m,arm=a,clock=q["track"],camera=q["camera"],binary=binary,log=digest(p/"stdout.log"),
               **{k:out[k] for k in ("writes","points","sensor","map_id","output_bytes")},
               **{k:out.get(k,"") for k in ("pose_sha","owner","source","model","action","active","changed","shift_mm")},
               wall_s=elapsed)
        publish(p,"complete",[r])
        print(s,m,a,r["points"],round(elapsed,3),flush=True)


def seal():
    models=[]
    returns=[]
    for s,m in PANEL:
        loc=where(s,m)
        group=[]
        for arm in ARMS:
            p=loc/arm
            r,=read(p/"complete.csv")
            assert (s,m,arm)==(r["scene"],r["mode"],r["arm"])
            assert r["log"]==digest(p/"stdout.log") and r["camera"]==digest(loc/"mav0/gt_trajectory.csv")
            f=artifact(p,arm)
            assert r["map_id"]==digest(f) and f.stat().st_size==int(r["output_bytes"])
            if arm=="go":
                q,=read(p/"observed.csv")
                assert q["input_sha"]==r["camera"] and q["rows"]==r["writes"]
                returns.append(q)
            else:
                assert int(r["points"])==len(unpack(f.read_bytes()))
                if arm!="compact":
                    assert r["pose_sha"]==digest(p/"return/poses.f32")
            group.append(r)
        for key in ("camera","clock","sensor","writes"):
            assert len({r[key] for r in group})==1
        for key in ("owner","source","points","output_bytes"):
            assert len({r[key] for r in group[2:]})==1
        models+=group
    assert len(models)==192 and len(returns)==32
    publish(OUT,"returned",returns)
    publish(OUT,"maps",models)
    print("sealed",len(models),len(returns),flush=True)


def poses():
    from experiments.v3ad_sensor import source_folder,pairs
    from splatgain.v3.tum import poses as truth
    from splatgain.v3.trajectory import evaluate
    assert (OUT/"maps.csv").is_file()
    results=[]
    for s in DEV:
        f=source_folder(s,4)
        seq,_=pairs(f)
        refs=truth(f,[q[0] for q in seq])
        for m in MODES:
            p=where(s,m)
            state,=read(p/"ready.csv")
            assert digest(p/"full.npz")==state["track"]
            with np.load(p/"full.npz",allow_pickle=False) as h:
                T,idx=h["T"],h["ids"]
            assert idx[0]==0 and seq[0][0] in refs
            written=idx%8==0
            common=np.array([seq[i][0] in refs for i in idx[written]])
            A=np.stack([refs[seq[i][0]] for i in idx[written][common]])
            goal=T[0]@np.linalg.solve(A[0],A)
            for a in ("input",*ARMS[2:]):
                if a=="input":
                    current=T[written]
                else:
                    path=p/a/"return/poses.f32"
                    row,=read(p/a/"complete.csv")
                    assert digest(path)==row["pose_sha"]
                    current=np.fromfile(path,"<f4").reshape(-1,4,4).astype("d")
                est=current[common]
                assert np.allclose(est[0],goal[0],atol=1.e-6)
                delta=np.linalg.solve(goal,est)
                xyz=1000.*np.linalg.norm(delta[:,:3,3],axis=1)
                rot=np.degrees(Rotation.from_matrix(delta[:,:3,:3]).magnitude())
                results.append(dict(scene=s,mode=m,arm=a,planned=len(common),valid=len(est),
                    anchor_mm=np.sqrt(np.mean(xyz**2)),angle_deg=np.sqrt(np.mean(rot**2)),
                    anchor_p90_mm=np.percentile(xyz,90),**evaluate(est,A)))
    publish(OUT,"pose_check",results)


def score(s,m):
    import torch
    from experiments.v3l_score import query_list,measured,render,field
    from experiments.v3x_export import metric,planes,ssim,summary,fill,compare
    from experiments.v3af_reference import context,counts,report
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.068)
    group=[x for x in read(OUT/"maps.csv") if x["scene"]==s and x["mode"]==m]
    assert tuple(x["arm"] for x in group)==ARMS
    loc=where(s,m)
    os.chdir(PRIOR)
    query_list.cache_clear()
    probes=[(i,q,measured(q),context(q.depth.astype("d"))) for i,q in query_list(s) if q.pose is not None]
    net=metric()
    table=[]
    with torch.inference_mode():
        for row in group:
            a=row["arm"]
            p=loc/a
            f=artifact(p,a)
            assert digest(f)==row["map_id"]
            cloud=field(p,True)[0] if a=="go" else planes(torch.from_numpy(unpack(f.read_bytes())).cuda())
            result,buf,acc=[],[],Counter()
            for i,q,geom,shape in probes:
                rgb,z=render(cloud,q)
                target=np.rint(q.rgb*255).astype("u1")
                stats=compare(geom,z,z)[0]["sg"]
                tri=counts(q.depth.astype("d"),z,shape,relaxed=False)
                assert stats["ok10"]==tri["ok10"]
                result.append(dict(index=i,**stats,**{k:v for k,v in tri.items() if k.startswith("r")},
                  channels=target.size,sse=int(np.square(rgb.astype("i4")-target).sum(dtype="i8")),
                  ssim=ssim(target.astype("f")/255.,rgb.astype("f")/255.)))
                buf.append((target,rgb))
                if len(buf)==6:
                    fill(net,buf,result)
            if buf:
                fill(net,buf,result)
            for q in result:
                acc.update(q)
            acc["front"],acc["missing"]=acc["close"],acc["miss"]
            publish(p,"views",result)
            entry=dict(scene=s,mode=m,arm=a,map_id=row["map_id"],table=digest(p/"views.csv"),
                **summary(result),**{k:v for k,v in report(acc).items() if k.startswith("r")})
            table.append(entry)
            print(s,m,a,entry["ok10_pct"],entry["lpips"],flush=True)
    publish(loc,"scores",table)


def collect():
    rows=[]
    for s,m in PANEL:
        loc=where(s,m)
        group=read(loc/"scores.csv")
        assert tuple(q["arm"] for q in group)==ARMS
        for q in group:
            assert digest(loc/q["arm"]/"views.csv")==q["table"]
        rows.extend(group)
    for scene in DEV:
        assert len({(q["views"],q["valid"]) for q in rows if q["scene"]==scene})==1
    averages=[]
    for m in MODES:
        for a in ARMS:
            group=[r for r in rows if r["mode"]==m and r["arm"]==a]
            assert len(group)==4 and sum(int(q["views"]) for q in group)==81
            averages.append(dict(mode=m,arm=a,**{k:mean(float(q[k]) for q in group if q[k]!="") for k in KEYS}))
    publish(OUT,"scores",rows)
    publish(OUT,"summary",averages)
    print("checked",len(rows),sum(int(q["views"]) for q in rows),flush=True)


if __name__=="__main__":
    cv2.setNumThreads(1)
    assert __debug__
    part,*args=sys.argv[1:]
    if part in ("seal","poses","collect"):
        {"seal":seal,"poses":poses,"collect":collect}[part]()
    elif part=="score":
        score(*args)
    else:
        assert part in ("outside","native")
        build(*args,part)
