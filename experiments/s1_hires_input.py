"""Build full-resolution SeedMap snapshots without opening any scoring frames."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s1_video_audit import CLIPS
from splatgain.real.sequence import Sequence, digest
from splatgain.seedmap import SeedMap


def prepare(f, origin, factor):
    """Exactly the uint8/uint16 inputs handed to the independent application."""
    rgb = np.rint(f.rgb*255).astype(np.uint8)
    depth = np.rint(1000*np.where((f.depth>=.12)&(f.depth<=8.),f.depth,0.)).astype(np.uint16)
    pose = f.pose.copy()
    pose[:3,3] = origin + factor*(pose[:3,3]-origin)
    fingerprint = digest(rgb,depth,f.K,pose)
    return replace(f, pose=pose, rgb=rgb.astype(np.float32)/255.,
                   depth=depth.astype(np.float32)/1000.), fingerprint


def ms(t):
    return (perf_counter_ns()-t)/1.e6


def build(root, receipts, out, name, *, mapper=None):
    receipt = json.loads((receipts/name/"receipt.json").read_text(encoding="utf8"))
    seq = Sequence(root/CLIPS[name]/"sequence.json",stride=1)
    factor = 1. if name=="bonn" else .256
    if (seq.sha!=receipt["manifest"] or receipt["factor"]!=factor or receipt["scene"]!=name
            or receipt["shape"]!=[480,640] or len(seq.maps)!=3*len(seq.queries)):
        raise ValueError("unexpected input or reference protocol")
    folder = out/name
    folder.mkdir()
    mapper = SeedMap() if mapper is None else mapper
    if len(mapper.counts) or mapper.frames:
        raise ValueError("expected an empty input map")
    events, inputs = [], []
    start = perf_counter_ns()
    maps = seq.mapping()
    load_ms = ms(start)
    origin = maps[0].pose[:3,3]
    for i,(f,reference) in enumerate(zip(maps,receipt["inputs"],strict=True),1):
        t = perf_counter_ns()
        data, key = prepare(f,origin,factor)
        if reference!=key or data.size!=(480,640):
            raise ValueError(f"external application input mismatch at {name} {f.uid}")
        prep_ms = ms(t)
        inputs.append(key)
        t = perf_counter_ns()
        event = mapper.update(data)
        event.update(update_ms=ms(t),prep_ms=prep_ms)
        events.append(event)
        if i%3:
            continue
        # The map is append-only. Freeze just the changing tensors for older prefixes.
        # Orientation, scale, logit and identity are fixed from birth.
        t = perf_counter_ns()
        field = {k:v.numpy() for k,v in vars(mapper.field).items()}
        event["field_hash"] = digest(*field.values())
        if i==len(maps):
            mapper.save(folder/"final.npz")
        else:
            with (folder/f"prefix_{i}.npz").open("xb") as fp:
                np.savez(fp,center=field["center"],rgb=field["rgb"])
        event["freeze_ms"] = ms(t)
    record = dict(scene=name, manifest=seq.sha, factor=factor, origin=origin.tolist(), inputs=inputs,
                  events=events, load_ms=load_ms, points=len(mapper.counts), state=mapper.fingerprint,
                  numpy=np.__version__, torch=str(torch.__version__),
                  update_ms=sum(e["update_ms"] for e in events),
                  prep_ms=sum(e["prep_ms"] for e in events),
                  freeze_ms=sum(e.get("freeze_ms",0.) for e in events))
    (folder/"record.json").write_text(json.dumps(record,allow_nan=False),encoding="utf8")
    print(name, len(inputs), record["points"], record["update_ms"], flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT/"work")
    parser.add_argument("--receipts",type=Path,required=True)
    parser.add_argument("--folder",type=Path,required=True)
    a = parser.parse_args()
    torch.set_num_threads(1)
    a.folder.mkdir(parents=True,exist_ok=False)
    for name in CLIPS:
        build(a.root,a.receipts,a.folder,name)
