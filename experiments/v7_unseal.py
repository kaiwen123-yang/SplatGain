"""Only this post-seal worker opens the extra scan or TUM query channels."""
from types import SimpleNamespace
from unittest.mock import patch
import json
import os
import sys
import hashlib
import numpy as np
import cv2
import torch
from experiments.v4_sources import read,preload
from experiments.v4_queue import run,sha,ROOT,atomic
from experiments.v7_sources import HERE,NAMES,SCENES,source,manifest,relative,read_png,folder
from experiments.v7_holdout import ARMS,DEST
from experiments.v7_external import artifact
from experiments.v5_summary import verify_group
from experiments import v5_score as scoring,v4_controls as emit
from splatgain.v3.tum import poses,pairs,role
from splatgain.v3af_shape import triples
from splatgain.v5_wire import decode


def scan(s):
    m=manifest(s)
    K=np.asarray(m["K"])
    for r in m["frames"]:
        if r["role"]!="query":
            continue
        assert "depth"not in r and r["index"]%4==3
        depth=read_png(m,r,"reference")
        mask=read_png(m,r,"mask")
        if mask.ndim==3:
            assert np.array_equal(mask[...,0],mask[...,1]) and np.array_equal(mask[...,1],mask[...,2])
            mask=mask[...,0]
        assert np.isin(mask,[0,255]).all()and depth.ndim==2 and depth.dtype==np.uint16
        yield r["index"],relative(m,r),read_png(m,r,"rgb"),depth.astype("d")/256.,K,mask!=0


def tum(s):
    root=folder(s)
    clock=pairs(root)[0]
    refs=poses(root,[v[0] for v in clock])
    T=source(s)[3]
    table=read(HERE/"inputs"/s/"tracker/mav0/rgb0/data.csv")
    ids=[int(r["filename"][:6])for r in table]
    assert all(i%8==0 and role(i,40)=="sensor"for i in ids)
    j=next(j for j,i in enumerate(ids)if clock[i][0]in refs)
    origin=T[j]@np.linalg.inv(refs[clock[ids[j]][0]])
    for i,(t,u,line)in enumerate(clock):
        if role(i,40)!="query":
            continue
        assert i not in ids
        row=json.loads(line)
        q=origin@refs[t] if t in refs else np.full((4,4),np.nan)
        rgb=cv2.imread(str(root/row["rgb"]),cv2.IMREAD_COLOR)[:,:,::-1].copy()
        depth=cv2.imread(str(root/row["depth"]),-1)
        assert depth.dtype==np.uint16
        yield i,q,rgb,depth.astype("d")/5000.,np.asarray(row["K"]),None


def probes(s):
    from experiments.v3l_score import measured
    h=hashlib.sha256()
    count=missing=0
    for i,T,c,z,K,obj in (scan if s in SCENES else tum)(s):
        count+=1
        missing+=int(not np.isfinite(T).all())
        for x in (np.int64(i),T,c,z,K):
            h.update(x.tobytes())
        if obj is not None:
            h.update(obj.tobytes())
        yield T,c,z,K,measured(SimpleNamespace(depth=z)),{r:triples(z,r)for r in (3,7)},obj
    q=json.loads((HERE/"inputs"/s/"seal.json").read_text())
    assert count==q["queries"]
    atomic(DEST/"results"/(s+".json"),dict(scene=s,queries=count,lost=missing,hash=h.hexdigest()))


def fields(s):
    from experiments.v3w_quality import planes
    from experiments.v3h_render import scene
    maps={"compact":planes(torch.tensor(source(s)[-1],device="cuda")),"go":scene(artifact(s))}
    d=DEST/"maps"/s
    records=json.loads((d/"sealed.json").read_text())
    assert tuple(r["arm"]for r in records)==ARMS
    for r in records:
        file=d/(r["arm"]+".sgx")
        assert sha(file)==r["field"]
        maps[r["arm"]]=planes(torch.tensor(decode(file.read_bytes()),device="cuda"))
    return maps


def score(s):
    (DEST/"results").mkdir(exist_ok=True)
    with patch.multiple(scoring,probes=probes,fields=fields,ALL=("compact","go",*ARMS),BATCH=4),patch.object(emit,"ROOT",DEST):
        scoring.score(s)
    group=read(DEST/"results"/("panel_"+s+".csv"))
    quality=json.loads((DEST/"results"/(s+".json")).read_text())
    assert all(int(t["views"])==quality["queries"] and int(t["lost"])==quality["lost"] for t in group)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        score(sys.argv[1])
    else:
        verify_group(ROOT,"newmaps",7)
        run("freshscore",{s:(set(),"v7_unseal",[s],[f"fresh/panel/results/panel_{s}.csv",f"fresh/panel/results/{s}.json"])for s in NAMES},3)
        emit.save("fresh_scores",[r for s in NAMES for r in read(DEST/"results"/("panel_"+s+".csv"))])
        emit.save("fresh_queries",[json.loads((DEST/"results"/(s+".json")).read_text())for s in NAMES])
