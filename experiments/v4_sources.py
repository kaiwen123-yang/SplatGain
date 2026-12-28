"""Read-only adapters for frozen input cohorts. No evaluation frames in writes()."""
import csv
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from experiments.v4_queue import ROOT, sha

V3=Path(os.environ["SG_V3"])
BASE=Path(os.environ["BASE"])
TABLES=Path(__file__).resolve().parents[1]/"results"
TUM=("1_desk","1_desk2","1_xyz","1_room")
ETH=("cables_1","cables_2","plant_1","plant_scene_1","sfm_garden","sfm_lab_room_2")
SCAN=("bonn","vista","vista_new","vista_b3","meeting","office")


def preload():
    """Use the same prebuilt CUDA extension as the frozen evaluation."""
    import sys
    import torch
    import gsplat
    import gsplat_cuda
    gsplat.csrc=gsplat_cuda
    sys.modules["gsplat.csrc"]=gsplat_cuda


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


@contextmanager
def legacy():
    with patch.dict(os.environ,SG_RUN=str(V3)):
        yield


@contextmanager
def eth(s):
    with legacy():
        from experiments.v3bi_holdout import use,replay,LOCAL
        assert LOCAL.parent.parent==V3
        with use(),replay.cohort():
            video=replay.video_for(s)
            try:
                yield video,replay.eth_data
            finally:
                video.close()


def field(s,arm="au4",mode="sensor"):
    if s in TUM:
        group=mode if mode in ("direct","symmetric") else "symmetric"
        key={"au4":"prepared","plain4":"plain","mute4":"mute","pool4":"pool"}.get(arm,arm)
        loc=V3/"shared_front/clock"/group/"raw/r0"/s/key
        record,=[r for r in read(TABLES/"v3bt"/group/"raw_scores.csv")
                 if (r["scene"],r["arm"],r["rep"])==(s,key,"0")]
        h=record["map_id"]
    elif s in ETH:
        loc=V3/"second_external/replay"/mode/"maps"/s/arm
        record,=[r for r in read(TABLES/"v3bi/scores.csv")
                 if (r["scene"],r["arm"],r["mode"])==(s,arm,mode)]
        h=record["model"]
        if arm=="go":
            loc=V3/"second_external/replay"/mode/"external"/s
    else:
        assert s in SCAN
        loc=V3/"scanner/main/external"/s/arm
        record,=[r for r in read(TABLES/"v3bx/maps.csv")
                 if (r["scene"],r["arm"],r["mode"])==(s,arm,"main")]
        h=record["map_id"]
    if arm=="go":
        f,=(loc/"goRun/gs/merged").glob("*/point_cloud.ply")
    else:
        f=loc/"return/field.sg16"
        if not f.is_file():
            f=loc/"field.sg16"
    assert sha(f)==h,(s,arm,f)
    return f,record


def writes(s,arm="au4",mode="sensor"):
    cv2.setNumThreads(1)
    p,r=field(s,arm,mode)
    poses=p.parent/"poses.f32"
    T=np.fromfile(poses,"<f4").reshape(-1,4,4).astype("d")
    if s in TUM:
        group=mode if mode in ("direct","symmetric") else "symmetric"
        details,=[q for q in read(TABLES/"v3bt"/group/"raw_details.csv") if q["map_id"]==r["map_id"]]
        assert sha(poses)==details["pose_sha"]
        with legacy():
            from experiments.v3bq_sweep import expose
            rgb,z,K,initial,meta,_=expose(s,p.parents[1]/"tracker")
            assert meta["sensor"]==r["sensor"]
        z=z.astype("f")/5000
    elif s in ETH:
        assert sha(poses)==r["pose"]
        with eth(s) as (v,api):
            track,meta=api.track(v,mode)
            assert not set(track)&set(v.queries) and meta["sensor"]==r["sensor"]
            initial=np.stack(list(track.values()))
            rgb,z=map(np.stack,zip(*(v.read(i) for i in track)))
            z=z.astype("f")/5000
            K=v.K
    else:
        assert sha(poses)==r["pose_sha"]
        with legacy():
            from experiments.v3bx_input import load,sensor_image,bonn_depth,relative
            src,frames=load(s)
            rows=[q for q in frames if q["role"]=="map"]
            assert not any("reference" in q or "mask" in q for q in rows)
            initial=np.stack([relative(rows[0]["T_wc"],q["T_wc"],1 if s=="bonn" else .256) for q in rows])
            K=np.array(rows[0]["K"])
            rgb=np.stack([sensor_image(src,q["rgb"],True) for q in rows])
            z=np.stack([bonn_depth(src,q) if s=="bonn" else sensor_image(src,q["depth"])/1000 for q in rows]).astype("f")
    assert len(rgb)==len(z)==len(T)==len(initial)==int(r["writes"])
    return p,r,rgb,z,K,T,initial
