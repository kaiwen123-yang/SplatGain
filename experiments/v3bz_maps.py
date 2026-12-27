"""Same proposed and submitted poses, same decision, twenty-one delivered fields per group."""
from collections import Counter
from pathlib import Path
from statistics import mean
from hashlib import sha256
import json
import os
import sys
import subprocess

import cv2
import numpy as np

from experiments.v3aw_clock import command, check_output, recipe
from experiments import v3bk_fit as dense, v3bn_maps as direct, v3bs_maps as subpixel
from experiments.v3ad_sensor import DEV, read, publish, digest
from splatgain.v3x_compact import unpack
from experiments import v3bx_input as scan, v3av_equal as eth
from experiments.v3bk_tracks import PRIOR
from experiments.v3ag_audit import QUALITY

VIEW=("raw","bk_bearing","bn_direct","bs_symmetric")


def site(m,s):
    if m=="bs_symmetric":
        return subpixel.OUT,subpixel.nodes(s,"symmetric"),"symmetric"
    family=direct if m=="bn_direct" else dense
    name=m.split("_")[-1]
    return family.OUT,family.where(s,name),name


RUN=Path(os.environ["SG_RUN"])
ROOT=RUN/"range"
OUT=RUN/"results/v3bz"
BIN=ROOT/"native/sgrev"
RANGE=("cdf","cdf_one","cdf_many","cdf_only","cdf_notail","cdf_even","cdf_front","cdf_narrow",
       "cdf_wide","cdf_light","cdf_heavy","cdf_peak","cdf_width","cdf_tint",
       "cdf_short","cdf_cautious","cdf_depth","cdf_fast")
ARMS=("full","replace","five",*RANGE)
COHORT={**{m:DEV for m in VIEW},"scanner":scan.SCENES,"eth":tuple(eth.LOCK)}
PANEL=tuple((m,s) for m in COHORT for s in COHORT[m])
KEYS=(*QUALITY,"close_pct","distant_pct","capped_cm","r3_ok10_pct","r3_side_false_pct",
      "r3_three_shape_pct","r7_three_shape_pct")
assert len(ARMS)==21 and len(PANEL)==28


def context_for(m,s):
    if m=="eth":
        with eth.data():
            v=eth.first.video_for(s)
            try:
                k=v.low_K
                intr=",".join(f"{d:.13f}" for d in (k[0,0],k[1,1],k[0,2],k[1,2]))
            finally:
                v.close()
        src=eth.folder(s,eth.NAME)
        table=eth.PUB/"models.csv"
        mode="sensor"
    elif m=="scanner":
        loc=scan.where(s,"main")
        src=loc/"mav0"
        table=RUN/"results/v3bx/maps.csv"
        intr=read(loc/"verified.csv")[0]["calibration"]
        mode="main"
    else:
        folder,path,mode=site(m,s)
        table=folder/"maps.csv"
        src=path/"mav0"
        intr=None
    prior,=[r for r in read(table) if r["scene"]==s and r["mode"]==mode and r["arm"]=="au4"]
    assert prior["camera"]==digest(src/"gt_trajectory.csv")
    return src,prior,intr


def where(m,s):
    if (m,s) not in PANEL:
        raise ValueError("unlisted surface replay")
    return ROOT/"panel"/m/s


def asset(d,a):
    return d/("return/field.sg16" if a=="full" else f"return/bank/{a}.sg16")


def build(m,s):
    d=where(m,s)
    d.mkdir(exist_ok=True,parents=True)
    frame,ref,intr=context_for(m,s)
    cmd=command("au4",frame,d/"return")
    cmd[0]=BIN
    if intr is not None:
        cmd+=["--intrinsics",intr]
    cmd+=["--storage","packed","--bank","range"]
    if not (d/"output.json").exists():
        block=subprocess.check_output(cmd)
        (d/"output.part").write_bytes(block)
        (d/"output.part").replace(d/"output.json")
    q=json.loads((d/"output.json").read_text())
    assert q["packed"] and q["range_bank"] and q["model"]==digest(recipe("au4")[0])
    check_output("au4",q,d,ref,frame)
    assert q["camera"]==ref["camera"] and q["sensor"]==ref["sensor"] and q["points"]==int(ref["points"])
    initial=unpack(asset(d,"full").read_bytes())
    assert len(initial)==q["points"] and q["map_id"]==digest(asset(d,"full"))
    assert {p.stem for p in (d/"return/bank").glob("*.sg16")}==set(ARMS[1:])
    current=dict(scene=s,mode=m,weights=q["weights"],model=q["model"],writes=q["writes"],
           sensor=q["sensor"],camera=q["camera"],poses=q["pose_sha"],owner=q["owner"],
           source=q["source"],action=q["action"],old=q["old"],points=len(initial),bytes=q["output_bytes"],
           executable=digest(BIN),active_before=q["born"],log=digest(d/"output.json"))
    fields=[]
    for a in ARMS:
        f=asset(d,a)
        g=unpack(f.read_bytes())
        assert f.stat().st_size==q["output_bytes"] and g.shape==initial.shape
        assert np.array_equal(g[:,:7],initial[:,:7]) and np.isfinite(g).all()
        active=int((g[q["old"]:,10]>0.).sum())
        assert active<=q["born"]
        rows=dict(arm=a,field=digest(f),active=active,
                  changed=int(np.any(g!=initial,axis=1).sum()),
                  peak=int((g[:,10]!=initial[:,10]).sum()),width=int((g[:,7]!=initial[:,7]).sum()),
                  rgb=int(np.any(g[:,11:]!=initial[:,11:],axis=1).sum()))
        fields.append(dict(**current,**rows))
    publish(d,"sealed",fields)
    print("ready",s,m,len(fields),q["writes"],flush=True)


def seal():
    out=[]
    for m,s in PANEL:
        d=where(m,s)
        group=read(d/"sealed.csv")
        assert tuple(q["arm"] for q in group)==ARMS
        for k in ("sensor","camera","weights","model","action","owner","source","points","bytes","poses"):
            assert len({q[k] for q in group})==1
        for q in group:
            assert q["field"]==digest(asset(d,q["arm"])) and q["executable"]==digest(BIN)
        assert group[0]["poses"]==digest(d/"return/poses.f32") and group[0]["log"]==digest(d/"output.json")
        out+=group
    OUT.mkdir(exist_ok=True,parents=True)
    assert len(out)==588
    publish(OUT,"maps",out)
    print("sealed",len(out),"fields",flush=True)


def samples(m,s):
    from experiments.v3af_reference import context
    from experiments.v3l_score import query_list, measured
    if m=="eth":
        from experiments.eth_maps import measured as measure
        with eth.data():
            v=eth.first.video_for(s)
            try:
                for i,query in eth.first.eth_data.queries(v,"sensor"):
                    if query is not None:
                        t,rgb,z=query
                        depth=z.astype("d")/5000.
                        yield i,t,v.K,rgb,depth,measure(z),context(depth)
            finally:
                v.close()
    elif m=="scanner":
        from experiments.v3bx_score import prepare
        assert (RUN/"results/v3bx/scores.csv").is_file()
        for i,q,ref,ctx,*_ in prepare(s,"main"):
            yield i,q.pose,q.K,q.rgb,q.depth,ref,ctx
    else:
        os.chdir(PRIOR)
        query_list.cache_clear()
        for i,q in query_list(s):
            if q.pose is not None:
                z=q.depth.astype("d")
                yield i,q.pose,q.K,np.rint(q.rgb*255).astype("u1"),z,measured(q),context(z)


def score(m,s):
    import torch
    from experiments.eth_maps import draw,planes,metric,ssim,compare,summary,fill
    from experiments.v3af_reference import counts, report
    torch.cuda.set_per_process_memory_fraction(.074)
    torch.set_num_threads(1)
    d=where(m,s)
    group=[r for r in read(OUT/"maps.csv") if r["scene"]==s and r["mode"]==m]
    assert group==read(d/"sealed.csv")
    targets=list(samples(m,s))
    stamp=sha256()
    for i,t,k,c,z,*_ in targets:
        stamp.update(np.int64(i).tobytes()+t.tobytes()+k.tobytes()+c.tobytes()+z.tobytes())
    protected=stamp.hexdigest()
    results=[]
    net=metric()
    with torch.inference_mode():
        for row in group:
            a=row["arm"]
            path=asset(d,a)
            assert digest(path)==row["field"]
            model=planes(torch.from_numpy(unpack(path.read_bytes())).cuda())
            records,buf,total=[],[],Counter()
            for i,t,k,c,depth,ref,ctx in targets:
                rgb,z=draw(model,t,k,depth.shape)
                stats=compare(ref,z,z)[0]["sg"]
                shape=counts(depth,z,ctx,relaxed=False)
                assert shape["ok10"]==stats["ok10"]
                total.update(shape)
                records.append(dict(index=i,**stats,**{k:v for k,v in shape.items() if k.startswith("r")},
                    channels=c.size,sse=int(np.square(rgb.astype("i4")-c).sum(dtype="i8")),
                    ssim=ssim(c.astype("f")/255.,rgb.astype("f")/255.)))
                buf.append((c,rgb))
                if len(buf)==4:
                    fill(net,buf,records)
            if buf:
                fill(net,buf,records)
            publish(d,a,records)
            q=dict(mode=m,scene=s,arm=a,field=row["field"],table=digest(d/(a+".csv")),queries=protected,
                   **summary(records),**{k:v for k,v in report(total).items() if k.startswith("r")})
            results.append(q)
            print(m,s,a,q["ok10_pct"],q["close_pct"],q["ssim"],flush=True)
    publish(d,"scores",results)


def collect():
    all_rows,combined=[],[]
    for m,s in PANEL:
        group=read(where(m,s)/"scores.csv")
        assert tuple(r["arm"] for r in group)==ARMS
        for k in ("valid","queries","views"):
            assert len({r[k] for r in group})==1
        for r in group:
            assert digest(where(m,s)/(r["arm"]+".csv"))==r["table"]
        all_rows+=group
    for mode,scenes in COHORT.items():
        for arm in ARMS:
            group=[r for r in all_rows if r["mode"]==mode and r["arm"]==arm]
            assert {r["scene"] for r in group}==set(scenes)
            avg=dict(mode=mode,arm=arm,scenes=len(group),views=sum(int(r["views"]) for r in group))
            for k in KEYS:
                v=[float(q[k]) for q in group if q[k]!=""]
                avg[k]=mean(v) if v else ""
                avg[k+"_n"]=len(v)
            combined.append(avg)
    publish(OUT,"scores",all_rows)
    publish(OUT,"summary",combined)
    print("verified",len(all_rows),sum(int(r["views"]) for r in all_rows),flush=True)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    name,*args=sys.argv[1:]
    if name in ("seal","collect"):
        {"seal":seal,"collect":collect}[name]()
    else:
        assert tuple(args) in PANEL
        {"build":build,"score":score}[name](*args)
