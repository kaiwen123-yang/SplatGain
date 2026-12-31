"""Rebuild full maps after real camera corrections, using the original sensor lattice and native constructor."""
import ctypes
import json
import os
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from experiments.v4_queue import ROOT,run,atomic,sha
from experiments.v4_sources import read,TUM
from experiments.v4_controls import save
from experiments.v8_store import V7,gpu,init,parts,store,reopen
from experiments.v8_native import NATIVE,verify
from experiments.v8_condition_data import source,LAPS
from experiments.v8_admit import SET
from experiments.v8_birth_data import fetch
from experiments.v8_factor import DEST as FACTORS,LABELS,MODES
from experiments.v8_extra import recorded,SITES,data
from splatgain.v7_stream import checked_stream
from splatgain.v8_deploy import observations,infer,load


DEST=ROOT/"reflow"
SCENES=SET+LAPS
CAMERAS=("separate",*(k for k in LABELS if k not in ("stay","independent")))
SUBSET=("separate","direct","full_joint_11","checked_joint_11","full_unpaired_11","checked_unpaired_11")
ARMS=CAMERAS+tuple("base__"+k for k in SUBSET)
assert len(ARMS)==len(set(ARMS))==46
PHASES=tuple((s,m) for s in SCENES for m in MODES)


def trajectory(s,mode):
    receipt=ROOT/f"receipts/factor_make_{s}.json"
    job=json.loads(receipt.read_text())
    assert job["exit"]==0
    f=FACTORS/s/mode/"trajectory.npz"
    assert sha(f)==job["outputs"][f.relative_to(ROOT).as_posix()]
    case=fetch(s)[MODES.index(mode)]
    result={"separate":case["pose"].cpu().numpy()}
    with np.load(f,allow_pickle=False)as table:
        assert tuple(table.files)==LABELS
        for k in CAMERAS[1:]:
            result[k]=table[k]
        assert np.array_equal(result["separate"],table["stay"])
        assert np.array_equal(result["direct"],table["independent"])
    return result


def input_folder(path,color,depth):
    """The native seed reader uses ordered slots and the two sensor arrays. No tracking is rerun."""
    stream=path/"tracker"/"mav0"
    stream.mkdir(exist_ok=False,parents=True)
    n=len(depth)
    assert depth.shape==(n,120,160) and color.shape==(n,120,160,3)
    assert depth.dtype==np.uint16 and color.dtype==np.uint8
    manifest="#timestamp [ns],filename\n"+"".join(f"{i+1},{8*i:06d}.png\n" for i in range(n))
    for d in ("rgb0","depth0"):
        (stream/d).mkdir()
        (stream/d/"data.csv").write_text(manifest)
    with (stream/"coarse.bin").open("xb")as output:
        output.write(struct.pack("<4I",0x53474337,160,120,n))
        for c,z in zip(color,depth,strict=True):
            output.write(c.tobytes())
            output.write(z.astype("<u2",copy=False).tobytes())
    checked_stream(stream/"coarse.bin",n)
    return stream


def write_cameras(stream,t):
    assert np.isfinite(t).all() and np.allclose(np.linalg.det(t[:,:3,:3]),1.,atol=.00002)
    quat=Rotation.from_matrix(t[:,:3,:3]).as_quat()
    lines=["timestamp,px,py,pz,qx,qy,qz,qw"]
    for i,(a,q) in enumerate(zip(t,quat,strict=True)):
        lines.append(str(i+1)+","+",".join(format(x,".17g")for x in (*a[:3,3],*q)))
    (stream/"gt_trajectory.csv").write_text("\n".join(lines)+"\n")
    readback,_,_=observations(stream)
    assert np.allclose(t,readback,atol=2.e-6,rtol=0.)


def reconstruct(root,stream,k,editor):
    func=ctypes.CDLL(str(NATIVE/"seed.so")).produce_seed
    func.restype=ctypes.c_int
    func.argtypes=[ctypes.c_char_p,ctypes.c_char_p]+[ctypes.c_float]*4
    target=root/"seed.sg16"
    assert not target.exists()
    if func(os.fsencode(stream),os.fsencode(target),*k):
        raise RuntimeError("native map construction failed")
    record=infer(root,NATIVE,editor,32,3,2,intrinsics=k)
    output=root/"field.bin"
    assert sha(output)==record["field"] and output.stat().st_size==record["size"]
    buf=output.read_bytes()
    # Only these scratch files are reused. Persistent fields are stored outside this directory.
    assert root.resolve().parent==(ROOT/"tmp").resolve() and root.name.startswith("reflow-")
    for temp in (output,target):
        assert temp.is_file() and not temp.is_symlink()
        temp.unlink()
    return buf,record


@torch.no_grad()
def build(s,mode,programs=ARMS,publish=True):
    assert (s,mode) in PHASES and (not publish or programs==ARMS)
    init()
    verify()
    cameras=trajectory(s,mode)
    _,c,z,k,t,_,labels=source(s)
    b=(np.arange(len(t))%2)==1 if labels is None else labels
    assert len(t[b])==len(cameras["separate"])
    if mode=="natural":
        assert np.array_equal(t[b].astype("f"),cameras["separate"])
    material,=read(ROOT/"results/protected_inference.csv")
    model=load("odds",ROOT/"release"/material["file"],material["sha256"])
    dest=DEST/s/mode
    if publish:
        dest.mkdir(exist_ok=False,parents=True)
    ledger=[]
    records=[]
    with TemporaryDirectory(prefix="reflow-",dir=ROOT/"tmp")as tmp:
        scratch=Path(tmp)
        stream=input_folder(scratch,c,z)
        for arm in programs:
            key=arm.removeprefix("base__")
            target=t.copy()
            target[b]=cameras[key]
            assert np.array_equal(target[~b],t[~b])
            write_cameras(stream,target)
            raw,info=reconstruct(scratch,stream,k,model if key==arm else None)
            assert info["frames"]==len(t)
            expected=148+20*(info["total_old"]+info["total_new"])
            assert expected==len(raw)
            if publish:
                ledger.append(store(dest,arm,raw,expected))
            stats={x:info[x] for x in ("frames","width","groups","total_old","total_new","size","max_error")}
            records.append(dict(scene=s,condition=mode,arm=arm,source_cameras=int(b.sum()),**stats))
            print(s,mode,arm,expected,flush=True)
    if publish:
        atomic(dest/"sealed.json",ledger)
        save("reflow_"+s+"_"+mode,records)
    return records


@torch.inference_mode()
def grade(s,mode):
    from experiments import v8_panel,v7_unseal
    init()
    if s in SITES:
        compact=("compact",(gpu(data(s)[-1]),),"standard")
    else:
        compact=next(v for v in v8_panel.maps(s,False)if v[0]=="compact")
    fields=[compact]+[(k,tuple(gpu(v)for v in parts(buf)),"mix_rgb")for k,buf in reopen(DEST/s/mode,ARMS)]
    if s in SITES:
        temp=DEST/"audit"/s/mode
        (temp/"results").mkdir(parents=True,exist_ok=False)
        with recorded(),patch.multiple(v7_unseal,HERE=V7/"fresh",DEST=temp),patch.object(v8_panel,"probes",v7_unseal.probes):
            rows=v8_panel.score(s,fields)
        q,=[v for v in read(V7/"results/fresh_queries.csv")if v["scene"]==s]
        assert json.loads((temp/"results"/(s+".json")).read_text())["hash"]==q["hash"]
    else:
        rows=v8_panel.score(s,fields)
        v8_panel.validate(s,rows)
    ref,=[r for r in read(ROOT/"results/residual_score.csv")if r["scene"]==s and r["arm"]=="compact"]
    assert all(int(ref[k])==rows[0][k]for k in ("ok10","ok2","sse","views","lost","valid","distant","close","miss"))
    for r in rows[1:]:
        assert r["ok10"]-rows[1]["ok10"]==r["vs_fix"]-r["vs_break"]
    save(f"reflow_score_{s}_{mode}",[dict(condition=mode,**v)for v in rows])


def queue():
    rec=json.loads((ROOT/"receipts/factor.json").read_text())
    assert not rec["failed"] and (ROOT/"receipts/factor.exit").read_text().strip()=="0"
    for s in SCENES:
        assert sha(ROOT/f"receipts/factor_make_{s}.json")==rec["done"]["make_"+s]
    jobs={}
    for s,m in PHASES:
        files=[f"reflow/{s}/{m}/{v}" for v in ("sealed.json",*(a+".bin" for a in ARMS))]
        jobs[f"make_{s}_{m}"]=(set(),"v8_reflow",["make",s,m],files+[f"results/reflow_{s}_{m}.csv"])
    deps=set(jobs)
    for s,m in PHASES:
        jobs[f"read_{s}_{m}"]=(deps,"v8_reflow",["read",s,m],[f"results/reflow_score_{s}_{m}.csv"])
    run("reflow",jobs,4)
    for tag in ("reflow","reflow_score"):
        save(tag,[r for s,m in PHASES for r in read(ROOT/f"results/{tag}_{s}_{m}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if not sys.argv[1:]:
        queue()
    else:
        cmd,s,m=sys.argv[1:]
        assert (s,m) in PHASES
        {"make":build,"read":grade}[cmd](s,m)
