"""Rebuild and report after RGB-D recovery. Same input intersection isolates camera placement."""
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
from statistics import mean
import os
import sys
import cv2
import torch

from experiments import eth_data as data
from experiments import eth_external as external
from experiments import eth_retry as retry
from experiments import eth_maps as maps
from experiments import eth_audit as audit
from experiments.eth_bridge import STRESS
from experiments.eth_data import ROOT,PUB,read,publish,digest,Video

LANES = ("sparse","adjusted","overlap_old","overlap_new")
TARGET = PUB/"recovery"


def context(key):
    assert key in LANES
    active = ExitStack()
    (TARGET/key).mkdir(exist_ok=True,parents=True)
    for m in (data,external,retry,maps):
        active.enter_context(patch.multiple(m,ROOT=ROOT/key,PUB=TARGET/key))
    active.enter_context(patch.object(audit,"PUB",TARGET/key))
    return active


def identical(scene,key):
    a = read(ROOT/f"sensor/tracks/{scene}.csv")
    b = read(ROOT/f"{key}/sensor/tracks/{scene}.csv")
    return a==b


def evaluate(s,lane,phase):
    if s not in STRESS or lane not in LANES:
        raise ValueError("wrong recovery scene")
    if identical(s,lane):
        print("reused identical initial poses",s,lane,flush=True)
        return
    with context(lane):
        mode = "sensor"
        if phase=="baseline":
            retry.run(s,mode)
            q = audit.check(s,mode)
            if q is not None:
                publish(TARGET/lane,s+"_integrator",[q])
            return
        video = Video(s)
        try:
            if phase=="build":
                maps.build(video,mode)
            elif phase=="score":
                maps.score(video,mode)
            else:
                raise ValueError("invalid phase")
        finally:
            video.close()


def collect():
    all_rows = []
    for s in STRESS:
        records = read(TARGET/f"{s}_poses.csv")
        for lane in ("original",*LANES):
            origin = lane=="original" or identical(s,lane)
            group = PUB if origin else TARGET/lane
            rows = read(group/f"{s}_sensor_quality.csv")
            control, = [v for v in records if v["lane"]==lane]
            assert len(rows) in (10,11)
            assert all(v["sensor"]==control["sensor"] and v["track"]==control["track"] for v in rows)
            assert len({r["valid"] for r in rows})==1
            for arm in ("direct","attention","pool","external","go"):
                z = [r for r in rows if r["arm"].split("_",1)[0]==arm]
                if not z:
                    assert arm=="go" and read(group/f"{s}_sensor_attempts.csv")[-1]["accepted"]=="0"
                    continue
                assert len(z)==(3 if arm in maps.KINDS else 1)
                contract = {k:z[0][k] for k in ("views","valid","missing_ref","written","condition","track","sensor")}
                result = dict(scene=s,lane=lane,arm=arm,reused=int(origin and lane!="original"),**contract,
                            **{k:maps.measure_mean(z,k) for k in (*maps.SUMMARY,"bytes")})
                all_rows.append(result)
        paired = [q for q in all_rows if q["scene"]==s and q["lane"] in ("overlap_old","overlap_new")]
        assert len({q["sensor"] for q in paired})==1
        assert len({q["valid"] for q in all_rows if q["scene"]==s})==1
    publish(TARGET,"comparison",all_rows)
    print("ready",len(all_rows),flush=True)


if __name__=="__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if sys.argv[1]=="collect":
        collect()
    else:
        if sys.argv[3]!="baseline":
            torch.cuda.set_per_process_memory_fraction(.082)
        evaluate(*sys.argv[1:4])
