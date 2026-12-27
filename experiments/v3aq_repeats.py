"""Separate repeated map writes, network calls and fresh constructions; no queries at build time."""
from hashlib import sha256
import os
import sys

import cv2
import numpy as np
import torch

from experiments.v3aq_delivery import (ROOT, OUT, TRACKS, DEV, ingest, construct, sensors, example,
                                       Board, decide, finish, restore, publish, read, digest, tensor_id, unpack)
from splatgain.v3x_compact import HEADER

FOLDER = ROOT/"repeated"
REPEATS = ("start", "write", "infer", "rebuild", "again")


def difference(a,b):
    if len(a) != len(b):
        raise ValueError("different candidate counts")
    raw = [np.frombuffer(v[HEADER.size:-32], dtype="u1").reshape(-1,16) for v in (a,b)]
    x,y = unpack(a), unpack(b)
    delta = abs(x-y)
    return dict(records=len(x), bytes=len(a), byte_dist=int((raw[0]!=raw[1]).sum()),
                hdr_dist=sum(i!=j for i,j in zip(a[:HEADER.size],b[:HEADER.size],strict=True)),
                digest_dist=sum(i!=j for i,j in zip(a[-32:],b[-32:],strict=True)),
                changed=int((x!=y).any(1).sum()), xyz=int((x[:,:3]!=y[:,:3]).any(1).sum()),
                normals=int((x[:,3:7]!=y[:,3:7]).any(1).sum()),
                scales=int((x[:,7:10]!=y[:,7:10]).any(1).sum()),
                opacity=int((x[:,10]!=y[:,10]).sum()), rgb=int((x[:,11:]!=y[:,11:]).any(1).sum()),
                max_mm=float(np.linalg.norm(x[:,:3]-y[:,:3],axis=1).max()*1000.),
                max_peak=float(delta[:,10].max()), max_color=float(delta[:,11:].max()),
                changed_active=int(((x[:,10]>0)!=(y[:,10]>0)).sum()))


@torch.no_grad()
def build(mode,s):
    root = FOLDER/mode/s
    raw, meta = ingest(TRACKS[mode]/"external"/s/"mav0")
    model, checkpoint = restore("joint",11)
    rows = []
    for label in REPEATS:
        if label in ("start", "rebuild", "again"):
            src = construct(sensors(raw))
            entry = example(src.data,source=src)
            b = Board(**entry["board"])
        if label != "write":
            x,u = decide(src,b,entry["features"],"joint",model)
        step = finish(src,x,u,raw,root/label)
        a = (root/"start"/"field.sg16").read_bytes()
        blob = (root/label/"field.sg16").read_bytes()
        if label=="start":
            owner, f, prior, fixed = src.owner.clone(), entry["features"].clone(), x.clone(), u.clone()
        assert torch.equal(owner, src.owner)
        rec = dict(mode=mode,scene=s,arm=label,model=checkpoint,**meta,
                   field=tensor_id(src.field),features=tensor_id(entry["features"]),
                   factor=tensor_id(b.white),assignment=step["assignment"],applied=step["applied"],
                   map_id=step["map_id"],candidates=tensor_id(owner),born=step["born"],
                   feature_linf=float((f-entry["features"]).abs().max()),
                   camera_linf=float((prior-x).abs().max()), decisions=int(((fixed!=u)&b.available).any(1).sum()),
                   **difference(a,blob))
        rows.append(rec)
        print(mode,s,label,rec["decisions"],rec["changed"],rec["max_mm"],flush=True)
    publish(root,"closed",rows)


def files(mode,s):
    root = FOLDER/mode/s
    for r in read(root/"closed.csv"):
        yield r["arm"],root/r["arm"]
    if (mode,s)==("raw","1_desk2") and (ROOT/"smokecold"/"field.sg16").exists():
        yield "pilot",ROOT/"preflight"/"joint"
        yield "cold",ROOT/"smokecold"


def panel():
    all_rows = []
    for mode in TRACKS:
        for s in DEV:
            root = FOLDER/mode/s
            runs = read(root/"closed.csv")
            assert tuple(r["arm"] for r in runs) == REPEATS
            assert len({(r["sensor"],r["camera"],r["candidates"],r["model"]) for r in runs}) == 1
            for r in runs:
                assert r["map_id"] == digest(root/r["arm"]/"field.sg16")
            for k in ("features","factor","field"):
                assert len({r[k] for r in runs[:3]})==1
            assert runs[0]["assignment"] == runs[1]["assignment"]
            all_rows.extend(runs)
    OUT.mkdir(exist_ok=True,parents=True)
    publish(OUT,"repeats",all_rows)
    if (ROOT/"smokecold"/"field.sg16").exists():
        maps = [(p/"field.sg16").read_bytes() for p in (ROOT/"preflight"/"joint",ROOT/"smokecold")]
        publish(OUT,"preflight",[dict(a=sha256(maps[0]).hexdigest(),b=sha256(maps[1]).hexdigest(),
                                      **difference(*maps))])


@torch.no_grad()
def score(mode,s):
    from experiments.v3ag_maps import score_one,queries
    from experiments.v3x_export import metric,query_list
    os.chdir(TRACKS[mode])
    query_list.cache_clear()
    table = read(OUT/"repeats.csv")
    base, records, net, samples = {}, [], metric(), queries(s)
    for label,d in files(mode,s):
        h = digest(d/"field.sg16")
        if label in REPEATS:
            assert h==next(q["map_id"] for q in table if (q["mode"],q["scene"],q["arm"])==(mode,s,label))
        if label == "pilot":
            base = {}
        measured = score_one(s,d,net,samples,base)
        records.append(dict(mode=mode,scene=s,arm=label,map_id=h,**measured))
        print(label, measured["ok10_pct"], measured["net"], flush=True)
    publish(FOLDER/mode/s,"measured",records)


def collect():
    panel()
    records = []
    for mode in TRACKS:
        for s in DEV:
            for r,(a,d) in zip(read(FOLDER/mode/s/"measured.csv"),files(mode,s),strict=True):
                assert r["arm"]==a and digest(d/"field.sg16")==r["map_id"]
                assert digest(d/"views.csv")==r["table"]
                assert int(r["net"]) == int(r["gained"])-int(r["harmed"])
                records.append(r)
    publish(OUT,"repeat_scores",records)
    print("verified",len(records),sum(int(r["views"]) for r in records),flush=True)


if __name__ == "__main__":
    assert __debug__
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    action = sys.argv[1]
    if action in ("collect","panel"):
        {"collect":collect,"panel":panel}[action]()
    else:
        mode,s=sys.argv[2:]
        assert mode in TRACKS and s in DEV
        torch.cuda.set_per_process_memory_fraction(.115 if action=="build" else .08)
        {"build":build,"score":score}[action](mode,s)
