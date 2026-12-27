"""Run the retained external application and native learned programs on the same 449 recovered frames."""
from contextlib import contextmanager
import json
import subprocess
import sys
from statistics import mean
from unittest.mock import patch
import cv2
import numpy as np

from experiments import v3ag_transfer as first
from experiments.v3av_maps import WORK,ROOT,OUT,recover,folder,read,publish,digest,LOCK,MAPS,path
from experiments.v3aw_clock import BINARY,recipe,command,check_output

RUN=ROOT/"equal"
RECEIPTS=RUN/"records"
PUB=OUT/"paired"
NAME="anchored_available"
NATIVE=("au4","ah4","plain4","pool4","mute4","au3")


@contextmanager
def data():
    with patch.multiple(first,LOCAL=RUN,LOG=RECEIPTS,PUB=PUB):
        with first.cohort():
            yield


def assignments(s):
    d=RUN/"sensor"
    for name in ("reports","tracks","external","maps","scores"):
        (d/name).mkdir(exist_ok=True,parents=True)
    with data():
        v=first.video_for(s)
        try:
            poses,_=recover(s,"anchored")
            _,_,input_hash=v.mapping(list(poses))
            p,=[q for q in read(WORK/s/"clocks.csv") if q["name"]==NAME]
            assert p["sensor"]==input_hash and p["source"]==NAME
            manifest=[dict(index=i,time=v.times[i],T_wc=json.dumps(poses[i].tolist(),separators=(",",":"))
                      if i in poses else "") for i in v.writes]
            publish(d/"tracks",s,manifest)
            track=digest(d/"tracks"/(s+".csv"))
            meta=dict(scene=s,mode="sensor",frames=len(v.times),scheduled=len(v.writes),
                      written=len(poses),missing=len(v.writes)-len(poses),queries=len(v.queries),
                      sensor=input_hash,track=track,mono=v.component_sha[0],rgbd=v.component_sha[1])
            publish(d/"reports",s,[meta])
            stored,info=first.eth_data.track(v,"sensor")
            assert list(stored)==list(poses) and all(np.array_equal(poses[k],stored[k]) for k in poses)
            # The RGB-D content is shared; each external run owns its own configuration and run files.
            target=d/"external"/s/"mav0"
            for channel in ("rgb0","depth0"):
                h=target/channel
                h.mkdir(parents=True,exist_ok=True)
                reference=folder(s,NAME)/channel/"data"
                if not (h/"data").exists():
                    (h/"data").symlink_to(reference,target_is_directory=True)
                assert (h/"data").samefile(reference)
            print("matched",s,meta["written"],flush=True)
        finally:
            v.close()


def external(s):
    with data():
        first.external(s,"sensor")
        items=read(RECEIPTS/f"{s}_sensor_checked.csv")
        for attempt in items:
            root=first.eth_retry.folder("sensor",attempt["variant"])/"external"/s/"mav0"
            for f in ("gt_trajectory.csv","rgb0/data.csv","depth0/data.csv"):
                assert digest(root/f)==digest(folder(s,NAME)/f)
        print("external verified",s,items[-1]["accepted"],flush=True)


def build(s):
    with data():
        v=first.video_for(s)
        try:
            _,meta=first.eth_data.track(v,"sensor")
            supplied=folder(s,NAME)
            p,=[q for q in read(WORK/s/"clocks.csv") if q["name"]==NAME]
            assert digest(supplied/"gt_trajectory.csv")==p["camera"]
            k=v.low_K
            cal=",".join(f"{d:.13f}" for d in (k[0,0],k[1,1],k[0,2],k[1,2]))
            rows=[]
            for method in (*MAPS,*NATIVE):
                d=RUN/"sensor/maps"/s/method
                d.mkdir(exist_ok=True,parents=True)
                if method in MAPS:
                    prev,=[q for q in read(OUT/"maps.csv") if q["scene"]==s and q["name"]==NAME and q["mapper"]==method]
                    old=path(s,NAME,method)
                    assert digest(old)==prev["model"] and prev["sensor"]==meta["sensor"]
                    model=prev["model"]
                    points=prev["points"]
                    origin=prev["origin"]
                    source=old
                    event=dict(pose="",birth="",active="",changes="",owner="",weights="",parameters="",ray_hits="")
                else:
                    file=d/"program.json"
                    if not file.exists():
                        cmd=command(method,supplied,d/"return")+["--intrinsics",cal]
                        raw=subprocess.check_output(cmd)
                        tmp=d/"program.tmp"
                        tmp.write_bytes(raw)
                        tmp.replace(file)
                    q=json.loads(file.read_text())
                    check_output(method,q,d,dict(writes=meta["written"],sensor=meta["sensor"]),supplied)
                    assert q["model"]==digest(recipe(method)[0])
                    source=d/"return/field.sg16"
                    model=q["map_id"]
                    points=q["points"]
                    origin=digest(BINARY)
                    event=dict(pose=q["pose_sha"],birth=q["born"],active=q["active"],changes=q["changed"],
                               owner=q["owner"],weights=q["weights"],parameters=q["parameters"],ray_hits=q["ray_hits"])
                target=d/"field.sg16"
                if not target.exists():
                    target.symlink_to(source)
                assert target.samefile(source) and digest(target)==model
                rows.append(dict(arm=method,model=model,points=points,bytes=target.stat().st_size,
                                 origin=origin,variant="integrated" if method in NATIVE else "analytic",**event))
                print("delivered",s,method,points,flush=True)
            attempt=read(RECEIPTS/f"{s}_sensor_checked.csv")[-1]
            if int(attempt["accepted"]):
                row=dict(scene=s,mode="sensor",variant=attempt["variant"],arm="go")
                f=first.artifact(row)
                assert digest(f)==attempt["sha"]
                rows.append(dict(arm="go",model=attempt["sha"],points=attempt["points"],bytes=f.stat().st_size,
                                 origin=first.PARAMS,variant=attempt["variant"],
                                 pose="",birth="",active="",changes="",owner="",weights="",parameters="",ray_hits=""))
            publish(RECEIPTS,s+"_sensor_maps",[
                dict(scene=s,mode="sensor",sensor=meta["sensor"],track=meta["track"],
                     writes=meta["written"],camera=p["camera"],**q) for q in rows])
        finally:
            v.close()


def panel():
    PUB.mkdir(exist_ok=True,parents=True)
    records,attempts=[],[]
    with data():
        for s in LOCK:
            hist=read(RECEIPTS/f"{s}_sensor_checked.csv")
            attempts.extend(hist)
            seq=read(RECEIPTS/f"{s}_sensor_maps.csv")
            accepted=int(hist[-1]["accepted"])
            assert tuple(r["arm"] for r in seq)==(*MAPS,*NATIVE,*(("go",) if accepted else ()))
            assert len({(r["sensor"],r["track"],r["writes"],r["camera"]) for r in seq})==1
            for r in seq:
                assert r["model"]==digest(first.artifact(r))
            records.extend(seq)
    assert sum(int(r["writes"]) for r in records if r["arm"]=="au4")==449
    publish(PUB,"models",records)
    publish(PUB,"external",attempts)
    print("models",len(records),"external attempts",len(attempts),flush=True)


def score(s):
    with data():
        first.evaluate(s,"sensor")
        for q in read(RECEIPTS/f"{s}_sensor_scores.csv"):
            if q["arm"] in MAPS:
                prior,=[r for r in read(OUT/"scores.csv") if r["lane"]=="anchored" and r["scope"]=="available"
                        and r["scene"]==s and r["mapper"]==q["arm"]]
                assert q["model"]==prior["model"] and q["valid"]==prior["valid"]
                for m in ("ok10_pct","ok2_pct","miss_pct","psnr","ssim","lpips"):
                    assert abs(float(q[m])-float(prior[m]))<1.e-6,(s,m)
        print("confirmed",s,flush=True)


def collect():
    panel()
    totals=[]
    readouts=[]
    metrics=("ok2_pct","ok10_pct","edge10_pct","mae_cm","close_pct","miss_pct","r3_ok10_pct",
             "r3_side_false_pct","r3_three_shape_pct","r7_three_shape_pct","psnr","ssim","lpips","bytes")
    for s in LOCK:
        group=read(RECEIPTS/f"{s}_sensor_scores.csv")
        assert all(len({q[k] for q in group})==1 for k in ("valid","queries","views","sensor","track"))
        for row in group:
            assert digest(RUN/f"sensor/scores/{s}"/row["arm"]/"views.csv")==row["table"]
        readouts.extend(group)
    for a in (*MAPS,*NATIVE,"go"):
        chosen=[q for q in readouts if q["arm"]==a]
        if not chosen:
            continue
        row=dict(arm=a,scenes=len(chosen),writes=sum(int(r["writes"]) for r in chosen),
                 views=sum(int(r["views"]) for r in chosen))
        if a!="go":
            assert (row["scenes"],row["writes"],row["views"])==(6,449,401)
        for k in metrics:
            valid=[float(r[k]) for r in chosen if r[k]]
            row[k]=mean(valid) if valid else ""
            row[k+"_n"]=len(valid)
        totals.append(row)
    publish(PUB,"scores",readouts)
    publish(PUB,"summary",totals)
    print("validated",len(readouts),sum(int(q["views"]) for q in readouts),"logical reads",flush=True)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    task=sys.argv[1]
    if task in ("panel","collect"):
        {"panel":panel,"collect":collect}[task]()
    else:
        s=sys.argv[2]
        assert s in LOCK
        {"stage":assignments,"external":external,"build":build,"score":score}[task](s)
