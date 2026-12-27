"""Freeze new public scenes and non-query poses before any method sees the query RGB-D."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import json
import os
import sys

import cv2
import numpy as np
from experiments import v3ag_holdout as old,v3ag_transfer as replay
from experiments.v3av_track import prefix
from experiments.eth_input import read,publish,digest

LOCK={"cables_1":(1180,448816030,123165209),"cables_2":(98,36859907,12550270),
      "plant_1":(70,24623715,8131103),"plant_scene_1":(740,253054000,134000634),
      "sfm_garden":(674,358322384,158081606),"sfm_lab_room_2":(125,39727737,17818791)}
RUN=Path(os.environ["SG_RUN"])
HOME=RUN/"second_external"
PUB=RUN/"results/v3bi"
LOCAL=HOME/"replay"
LOG=HOME/"receipts"
VIEWS=("known","sensor")
NATIVE=("au4","ah4","plain4","pool4","mute4","au3")
EQUAL=("joint","plain","pool","external","sequential","half","stop","complete","mute","prior_outside")
FROZEN=("base","ordered_fit","predicted")
SEEDS=(11,29,47)
BRANCHES=tuple(f"{a}_{seed}" for seed in SEEDS for a in EQUAL)
METHODS=("compact",*NATIVE,*FROZEN,*BRANCHES)
assert len(set(METHODS))==len(METHODS)==40


@contextmanager
def use():
    with patch.multiple(old,LOCK=LOCK,ROOT=HOME,PUB=PUB,SOURCE=HOME/"source"):
        with patch.multiple(replay,LOCK=LOCK,ROOT=HOME,PUB=PUB,LOCAL=LOCAL,LOG=LOG):
            yield


def acquire(s):
    with use():
        old.acquire(s)
        old.verify(s)


def manifest():
    with use():
        items=[q for s in LOCK for q in old.verify(s)]
        publish(PUB,"inputs",items)
        print("complete",len(items),sum(int(q["bytes"]) for q in items),flush=True)


def calibrate(s):
    # These files are an isolated sensor-only interface. The reference trajectory
    # is used only to produce the named known-pose track and for scoring.
    with use(),replay.cohort():
        v=replay.video_for(s)
        try:
            stop=(len(v.times)//16)*8+1
            bridge,poses,steps,votes,a,b=prefix(v,len(v.times))
            early,cut,prior,pvotes,_,_=prefix(v,stop)
            for full,left in ((bridge,early),(poses,cut)):
                assert list(left)==[j for j in full if j<stop]
                assert all(np.array_equal(left[i],full[i]) for i in left)
            assert steps[:len(prior)]==prior and votes[:len(pvotes)]==pvotes
            assert not set(poses)&set(v.queries)
            assert set(poses)<=set(v.writes)
            gate=LOCAL/"sensor"
            for area in ("reports","tracks","external","maps","scores"):
                (gate/area).mkdir(exist_ok=True,parents=True)
            publish(gate/"reports",s+"_bridge",steps)
            publish(gate/"reports",s+"_anchors",votes)
            publish(gate/"tracks",s,[dict(index=i,time=v.times[i],
                 T_wc=json.dumps(poses[i].tolist(),separators=(",",":")) if i in poses else "") for i in v.writes])
            _,_,sensor=v.mapping(list(poses))
            record=dict(scene=s,mode="sensor",frames=len(v.times),scheduled=len(v.writes),written=len(poses),
                missing=len(v.writes)-len(poses),queries=len(v.queries),sensor=sensor,
                track=digest(gate/"tracks"/(s+".csv")),mono=v.component_sha[0],rgbd=v.component_sha[1],
                localization_s=a+b,localized_nonquery=len(bridge))
            publish(gate/"reports",s,[record])
            loaded,_=replay.eth_data.track(v,"sensor")
            assert list(loaded)==list(poses) and all(np.array_equal(poses[i],loaded[i]) for i in poses)
            replay.eth_track.store(v,"known")
            tracks=[]
            for mode in VIEWS:
                given,data=replay.eth_data.track(v,mode)
                assert data["scene"]==s and data["mode"]==mode
                tracks.append(dict(**data,height=v.shape[0],width=v.shape[1],
                         prefix_equal=1 if mode=="sensor" else "",stop=stop if mode=="sensor" else "",
                         returns=len(steps) if mode=="sensor" else "",camera_count=len(given)))
            publish(LOG,s+"_tracks",tracks)
            print(s,len(poses),len(v.writes),stop,flush=True)
        finally:
            v.close()


def collect():
    info=[]
    for s in LOCK:
        pair=read(LOG/(s+"_tracks.csv"))
        assert tuple(r["mode"] for r in pair)==VIEWS
        for r in pair:
            assert int(r["camera_count"])==int(r["written"])
            assert int(r["written"])+int(r["missing"])==int(r["scheduled"])
            assert digest(LOCAL/r["mode"]/"tracks"/(s+".csv"))==r["track"]
        info.extend(pair)
    publish(PUB,"tracks",info)
    print(len(info),"frozen pose sequences",flush=True)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    name=sys.argv[1]
    if name in ("manifest","collect"):
        {"manifest":manifest,"collect":collect}[name]()
    else:
        assert sys.argv[2] in LOCK
        {"acquire":acquire,"calibrate":calibrate}[name](sys.argv[2])
