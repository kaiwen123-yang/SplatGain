"""Matched 640x480 input control for held objects, using write frames only."""
import json
import os
import sys
from unittest.mock import patch

import cv2
import numpy as np

from experiments.v7_scanbank import HERE,source,data,go
from experiments.v7_map import ROOT,run,sha,atomic,read,emit
from experiments.eth_external import configure
from experiments.v3ad_baseline import files

TARGET=HERE/"full"
RUNS=TARGET/"comparison"


def full_config(raw,k,name):
    # v7_external calls configure with the K of the sparse grid at offset (1,1).
    if name not in ("okvis2.yaml","se2.yaml"):
        return raw
    full=k.copy()
    full[:2]*=4
    full[:2,2]+=1
    text=configure(raw,full,name)
    if name=="okvis2.yaml":
        assert text.count("image_dimension: [160, 120]")==3
        return text.replace("image_dimension: [160, 120]","image_dimension: [640, 480]")
    for old,new in (("  width: 160\n","  width: 640\n"),("  height: 120\n","  height: 480\n")):
        assert text.count(old)==1
        text=text.replace(old,new)
    return text


def prepare(s):
    assert s in data.AVAILABLE
    c,z,k,T,_=source(s)
    assert z.shape==(18,480,640) and len(T)==18
    base=HERE/"inputs"/s
    prev=json.loads((base/"seal.json").read_text())
    p=base/"tracker/mav0"
    d=TARGET/"inputs"/s
    src=d/"tracker/mav0"
    src.mkdir(exist_ok=True,parents=True)
    for ch in ("rgb0","depth0"):
        (src/ch/"data").mkdir(exist_ok=True,parents=True)
    for name in ("gt_trajectory.csv","rgb0/data.csv","depth0/data.csv"):
        if not (src/name).exists():
            (src/name).write_bytes((p/name).read_bytes())
        assert sha(src/name)==sha(p/name)
    rows=read(p/"rgb0/data.csv")
    assert rows==read(p/"depth0/data.csv") and len(rows)==18
    for i,line in enumerate(rows):
        for ch,a in (("depth0",z[i]),("rgb0",c[i,:,:,::-1])):
            item=src/ch/"data"/line["filename"]
            if not item.exists():
                assert cv2.imwrite(str(item),a)
            assert np.array_equal(cv2.imread(str(item),-1),a)
            assert np.array_equal(cv2.imread(str(p/ch/"data"/line["filename"]),-1),a[1::4,1::4])
    table,h=files(src)
    assert table==rows and h==prev["native"]
    atomic(d/"seal.json",dict(sensor=h,camera=prev["camera"],writes=len(T),scene=s,
                              width=640,height=480,fx=k[0],fy=k[1],cx=k[2],cy=k[3]))


def artifact(s):
    with patch.object(go,"OUT",RUNS):
        return go.artifact(s)


def build(s):
    prepare(s)
    with patch.multiple(go,HERE=TARGET,OUT=RUNS,configure=full_config,source=source):
        go.build(s)


def summary():
    rows=[]
    for s in data.AVAILABLE:
        inlet=json.loads((TARGET/"inputs"/s/"seal.json").read_text())
        receipt=json.loads((RUNS/"runs"/s/"receipt.json").read_text())
        config=RUNS/"external"/s/"config"
        assert inlet["sensor"]==receipt["sensor"] and inlet["camera"]==receipt["camera"]
        assert bool(receipt["valid"])==(artifact(s)is not None)
        rows.append(dict(**receipt,width=inlet["width"],height=inlet["height"],
                         se2=sha(config/"se2.yaml"),okvis2=sha(config/"okvis2.yaml")))
    emit.save("object_held_full",rows)


if __name__=="__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    if sys.argv[1:]:
        build(sys.argv[1])
    else:
        tasks={s:(set(),"v7_fullref",[s],[f"object_study/full/comparison/runs/{s}/receipt.json",
                                         f"object_study/full/inputs/{s}/seal.json"])for s in data.AVAILABLE}
        run("object_full",tasks,2)
        summary()
