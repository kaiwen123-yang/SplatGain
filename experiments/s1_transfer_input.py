"""Registered meeting-room test: construct the four maps without opening a query."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from s1_hires_input import ROOT, Sequence, SeedMap, digest, ms, prepare, torch
from s1_lattice import Lattice
from s1_track import errors, estimate


def build(folder, key, mapper, frames, poses):
    dest = folder/key
    dest.mkdir()
    events = []
    for i,(f,pose) in enumerate(zip(frames,poses,strict=True),1):
        if pose is None:
            event = dict(uid=f.uid,points=len(mapper.counts),status="lost",update_ms=0.)
        else:
            t = perf_counter_ns()
            event = mapper.update(replace(f,pose=pose))
            event.update(status="committed",update_ms=ms(t))
        events.append(event)
        if i%3:
            continue
        field = {k:v.numpy() for k,v in vars(mapper.field).items()}
        event["field_hash"] = digest(*field.values())
        if i==len(frames):
            mapper.save(dest/"final.npz")
        else:
            with (dest/f"prefix_{i}.npz").open("xb") as fp:
                np.savez(fp,center=field["center"],rgb=field["rgb"])
    print(key,len(mapper.counts),mapper.frames,flush=True)
    return dict(events=events, commits=mapper.frames, state=mapper.fingerprint,points=len(mapper.counts),
                update_ms=sum(row["update_ms"] for row in events))


def run(path, folder):
    seq = Sequence(path,1)
    expected = json.loads((ROOT/"results/s1/metric_room_map.json").read_bytes())["input"]
    if (seq.sha!=expected["sequence_sha256"] or seq.info["scene"]!="meetingroom/bee_meetingroom1"
            or len(seq.maps)!=18 or len(seq.queries)!=6):
        raise ValueError("not the registered room")
    raw = seq.mapping()
    if any(f.size!=(480,640) for f in raw):
        raise ValueError("wrong image size")
    # Strip poses before constructing measurements. Only the pose-free tracker sees them.
    frames, inputs = [], []
    for f in raw:
        neutral = replace(f,pose=np.eye(4))
        sensor, _ = prepare(neutral,np.zeros(3),1.)
        frames.append(replace(sensor,pose=None))
        inputs.append(digest(np.rint(sensor.rgb*255).astype(np.uint8),
                             np.rint(sensor.depth*1000).astype(np.uint16),sensor.K))
    estimated, diagnostics = estimate(frames,True)
    runs = {"C_track":build(folder,"C_track",Lattice(4,3072,False),frames,estimated)}
    # The first use of the supplied map poses occurs after the sensor-only map is frozen.
    base = np.linalg.inv(raw[0].pose)
    refs = [base@f.pose for f in raw]
    refs[0] = np.eye(4)
    for T in refs:
        T[:3,3] *= .256
    for key,mapper in (("A",SeedMap()),("B",SeedMap(max_additions=3072)),("C",Lattice(4,3072,False))):
        runs[key] = build(folder,key,mapper,frames,refs)
    report = dict(registration="d68ed1d",manifest=seq.sha,scale=.256,inputs=inputs,
                  input_pose_hash=digest(*refs),estimated_pose_hash=digest(*[T for T in estimated if T is not None]),
                  first_inverse=base.tolist(),tracking=errors(estimated,refs),diagnostics=diagnostics,
                  cv2=cv2.__version__,torch=str(torch.__version__),numpy=np.__version__,arms=runs)
    (folder/"record.json").write_text(json.dumps(report,allow_nan=False),encoding="utf8")
    print(report["tracking"])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sequence",type=Path,default=ROOT/"work/s1/metric/meetingroom/bee/sequence.json")
    p.add_argument("--folder",type=Path,required=True)
    a = p.parse_args()
    a.folder.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    run(a.sequence,a.folder)
