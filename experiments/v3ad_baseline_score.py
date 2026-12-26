"""Full-resolution verification of all accepted external controls without retuning the comparator."""
from statistics import mean
from unittest.mock import patch
import os
import sys
import cv2
import torch
from experiments.v3ad_baseline import CONFIGS,HIGH,WORK,PUB,ROOT,ALL,DEV,schedule,digest,read,publish
from experiments.v3x_export import metric
from experiments.v3l_score import evaluate
from experiments.v3v_score import SUMMARY
from experiments.eth_next import scope,LOCAL,TARGET
from experiments import eth_maps as maps
from experiments.eth_data import Video,track


def sources(v,mode):
    _,meta = track(v,mode)
    fields = []
    for c in CONFIGS:
        if c in HIGH:
            continue
        d = schedule(v.name,c)
        h, = read(d/"attempt.csv")
        if h["accepted"]=="0":
            continue
        ply, = (d/"goRun/gs/merged").glob("*/point_cloud.ply")
        assert h["sensor"]==meta["sensor"] and h["track"]==meta["track"]
        assert h["output"]==digest(ply)
        fields.append(("go_"+c,c,ply,h["output"],int(h["points"])))
    return fields,meta


def plant():
    # The first evaluator expects arm == "go" to select the PLY reader. Run one at a time.
    s = "plant_3"
    with scope():
        v = Video(s)
        try:
            fields,meta = sources(v,"known")
            base = read(TARGET/"plant_3_known_quality.csv")[0]
            for field in fields:
                _,c,ply,sha,n = field
                d = WORK/c
                tag = d/"assessment"
                tag.mkdir(exist_ok=True)
                one = [("go",c,ply,sha,n)]
                with patch.multiple(maps,ROOT=d,PUB=tag,load_fields=lambda v,key:(one,meta)):
                    maps.score(v,"known")
                q, = read(tag/"plant_3_known_quality.csv")
                assert all(q[k]==base[k] for k in ("track","sensor","valid","views","queries"))
                publish(schedule(s,c),"score",[q])
        finally:
            v.close()


def tum(s):
    os.chdir(ROOT/"smooth")
    net = metric()
    old, = read(ROOT/f"smooth/scores/{s}/go_0/summary.csv")
    for c in CONFIGS:
        d = schedule(s,c)
        r, = read(d/"attempt.csv")
        assert r["log"]==digest(d/"process.log")
        if r["accepted"]=="0":
            continue
        g, = (d/"goRun/gs/merged").glob("*/point_cloud.ply")
        assert r["output"]==digest(g)
        if not (d/"summary.csv").is_file():
            evaluate(s,"go",0,d,d,net,save_views=False)
        x, = read(d/"summary.csv")
        assert x["map_sha"]==r["output"]
        assert all(x[k]==old[k] for k in ("views","valid","track","queries","writes"))
        publish(d,"score",[dict(x,table=digest(d/"per_view.csv"))])


def collect():
    receipts,rows,averages = [],[],[]
    for c in CONFIGS:
        for s in (DEV if c in HIGH else ALL):
            d = schedule(s,c)
            h, = read(d/"attempt.csv")
            assert h["scene"]==s and h["variant"]==c
            receipts.append(h)
            if h["accepted"]=="0":
                continue
            v, = read(d/"score.csv")
            assert h["points"]==v["points"] and v["track"]==h["track"]
            rows.append(dict(scene=s,variant=c,views=v["views"],valid=v["valid"],keyframes=h["keyframes"],
                 width=h["width"],bytes=h["bytes"],table=v["table"],**{k:v[k] for k in SUMMARY}))
        group = [r for r in rows if r["variant"]==c and r["scene"] in DEV]
        if len(group)==4:
            averages.append(dict(variant=c,scenes=4,width=group[0]["width"],
                           **{k:mean(float(r[k]) for r in group) for k in ("keyframes","bytes",*SUMMARY)}))
    assert len(receipts)==38
    for key,q in (("attempts",receipts),("scores",rows),("summary",averages)):
        publish(PUB,key,q)
    print("verified",len(rows),"of",len(receipts),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.06)
    cv2.setNumThreads(1)
    PUB.mkdir(exist_ok=True,parents=True)
    key = sys.argv[1]
    if key=="collect":
        collect()
    elif key=="plant_3":
        plant()
    elif key in DEV:
        tum(key)
    else:
        raise ValueError("unknown target")
