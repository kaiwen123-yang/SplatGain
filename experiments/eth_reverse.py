"""Offline RGB-D gap repair using later verified anchors. Never interpolate a missing camera."""
from contextlib import ExitStack
from functools import lru_cache
from unittest.mock import patch
from collections import Counter
import sys
import time

import cv2
import numpy as np

from experiments import eth_data
from experiments.eth_bridge import STRESS,store,graph,measure
from experiments.eth_data import Video,track,publish,read,ROOT,PUB
from splatgain.v3ab_bridge import Visible,link

KEYS = ("extended","relaxed","common")
TARGET = PUB/"reverse"


def bridge(video,prior):
    """Grow only from metric anchors. Try both orientations before rejecting a correspondence."""
    search = dict(prior)
    enhance = cv2.createCLAHE(clipLimit=2.,tileGridSize=(12,8))

    @lru_cache(maxsize=36)
    def frame(i):
        rgb,z = video.read(i)
        gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        return Visible(enhance.apply(gray),z.astype("f")/5000.,video.K)

    events = []
    ids = [i for i in range(len(video.times)) if i%8!=4]
    for name,indices in (("backward",ids[::-1]),("forward",ids)):
        last = None
        for i in indices:
            if i in search:
                last = i
                continue
            if last is None or abs(i-last)>12:
                continue
            a,b = frame(last),frame(i)
            for m in ("flow","sift"):
                x = link(a,b,m)
                if x is not None:
                    T = search[last]@np.linalg.inv(x[0])
                    rev = False
                else:
                    x = link(b,a,m)
                    if x is None:
                        continue
                    T = search[last]@x[0]
                    rev = True
                assert np.isfinite(T).all() and abs(np.linalg.det(T[:3,:3])-1)<1.e-5
                search[i] = T
                events.append(dict(index=i,source=last,pass_name=name,method=m,reverse=int(rev),**x[1]))
                last = i
                break
    assert not set(video.queries).intersection(search)
    assert all(np.array_equal(search[i],prior[i]) for i in prior)
    extended = {i:search[i] for i in video.writes if i in search}
    return extended,events


def run(scene):
    if scene not in STRESS:
        raise ValueError(scene)
    v = Video(scene)
    TARGET.mkdir(exist_ok=True,parents=True)
    try:
        with patch.object(eth_data,"ROOT",ROOT/"adjusted"):
            previous,h = track(v,"sensor")
        start = time.monotonic()
        extended,events = bridge(v,previous)
        duration = time.monotonic()-start
        local = ROOT/"reverse"/scene
        local.mkdir(exist_ok=True,parents=True)
        publish(local,"accepted",events)
        fixed,info = graph(v,extended)
        common = {i:fixed[i] for i in previous}
        updated = time.monotonic()-start
        # Compute all trajectories, including the common-frame ablation, before opening truth.
        x = store(v,extended,"extended",duration)
        y = store(v,fixed,"relaxed",updated)
        z = store(v,common,"common",updated)
        assert x["sensor"]==y["sensor"] and h["sensor"]==z["sensor"]
        assert set(common)==set(previous) and set(previous)<=set(extended)
        report = measure(v,dict(adjusted=(previous,h),extended=(extended,x),relaxed=(fixed,y),common=(common,z)))
        count = Counter(e["pass_name"] for e in events)
        changes = dict(scene=scene,previous=len(previous),current=len(extended),
                       forward=count["forward"],backward=count["backward"],**info)
        publish(TARGET,scene+"_graph",[changes])
        publish(TARGET,scene+"_poses",report)
        print(changes,flush=True)
    finally:
        v.close()


if __name__=="__main__":
    cv2.setNumThreads(1)
    cv2.setRNGSeed(3051)
    run(sys.argv[1])
