"""Same 578 private writes at two resolutions. No image queries or individual file identities exported."""
import csv
import hashlib
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from experiments.v5_data import source as original
from experiments.v7_map import ROOT,source,run,atomic,emit,sha,read,PRIVATE
from experiments.v7_fullref import full_config,configure,files
from experiments import v7_external as go
from experiments.v5_summary import verify_group

HOME=ROOT/"corridor_external"
LEVELS=("low","native")


def prepare(s,level):
    assert s in PRIVATE and level in LEVELS
    c,z,k,T,_=source(s,"direct")
    first=original(s)
    ids=read(first/"rgb0/data.csv")
    trajectory=read(first/"gt_trajectory.csv")
    reference=np.load(Path(os.environ["LAST"])/"corridor/indoor_retry_1219/eval_ns.npy")
    frame={int(t["id"]):int(t["t"])for t in
           read(Path(os.environ["COR"])/"paths"/s[-1]/"list.csv")}
    assert ids==read(first/"depth0/data.csv")and len(ids)==len(T)==len(trajectory)
    d=HOME/level/"inputs"/s
    dest=d/"tracker/mav0"
    for kind in ("rgb0","depth0"):
        (dest/kind/"data").mkdir(exist_ok=True,parents=True)
    raw=[]
    checked=[]
    total=hashlib.sha256()
    for name,pose,color,depth,matrix in zip(ids,trajectory,c,z,T,strict=True):
        f=name["filename"]
        idx=int(f[:6])
        stamp=frame[idx]
        assert idx%32==0 and stamp==reference[idx] and idx+1==int(pose["timestamp"])
        assert int(name["#timestamp [ns]"])==idx+1
        assert not raw or raw[-1][0]<stamp
        raw.append((stamp,f))
        translation=[float(pose["p"+a])for a in "xyz"]
        quaternion=[float(pose["q"+a])for a in "xyzw"]
        assert np.allclose(translation,matrix[:3,3],atol=1.e-9)
        assert np.allclose(Rotation.from_quat(quaternion).as_matrix(),matrix[:3,:3],atol=1.e-9)
        checked.append([stamp,*[pose[a]for a in ("px","py","pz","qx","qy","qz","qw")]])
        for kind,pixels in (("rgb0",color[:,:,::-1]),("depth0",depth)):
            out=dest/kind/"data"/f
            previous=first/kind/"data"/f
            assert np.array_equal(cv2.imread(str(previous),-1),pixels[1::4,1::4])
            if level=="low":
                if not out.exists():
                    out.symlink_to(previous)
                assert out.samefile(previous)
                expected=pixels[1::4,1::4]
            else:
                if not out.exists():
                    assert cv2.imwrite(str(out),pixels)
                expected=pixels
            assert np.array_equal(cv2.imread(str(out),-1),expected)
            total.update((expected[:,:,::-1]if kind=="rgb0"else expected).tobytes())
    for kind in ("rgb0","depth0","camera"):
        file=dest/("gt_trajectory.csv"if kind=="camera"else kind+"/data.csv")
        with file.open("w",newline="")as t:
            w=csv.writer(t,lineterminator="\n")
            if kind=="camera":
                w.writerow("timestamp px py pz qx qy qz qw".split())
                w.writerows(checked)
            else:
                w.writerow(["#timestamp [ns]","filename"])
                w.writerows(raw)
    schedule,sensor=files(dest)
    assert sensor==total.hexdigest()and len(schedule)==len(ids)
    if level=="low":
        assert sensor==files(first)[1]
    atomic(d/"seal.json",dict(scene=s,writes=len(T),sensor=sensor,camera=sha(dest/"gt_trajectory.csv")))


def build(s,level):
    prepare(s,level)
    folder=HOME/level
    config=full_config if level=="native"else configure
    with patch.multiple(go,HERE=folder,OUT=folder/"solver",source=lambda name:source(name,"direct"),configure=config):
        go.build(s)


def artifact(s,level):
    with patch.object(go,"OUT",HOME/level/"solver"):
        return go.artifact(s)


def receipts():
    results=[]
    for s in PRIVATE:
        controls=[]
        for level in LEVELS:
            p=HOME/level
            d=p/"solver/runs"/s
            rec=json.loads((d/"receipt.json").read_text())
            inputs=json.loads((p/"inputs"/s/"seal.json").read_text())
            controls.append(inputs["camera"])
            assert rec["camera"]==inputs["camera"]and rec["sensor"]==inputs["sensor"]and sha(d/"stdout.log")==rec["log"]
            assert int(artifact(s,level)is not None)==rec["valid"]
            cols=("scene","valid","status","paired","writes","exact","keyframes","points","max_m","max_rad","mapper","params")
            results.append(dict(resolution=level,**{k:rec[k]for k in cols}))
        assert len(set(controls))==1
    return results


if __name__=="__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    if sys.argv[1:]:
        build(*sys.argv[1:])
    else:
        verify_group(ROOT,"prior_sensor",3)
        tasks={level+"_"+s:(set(),"v7_private_go",[s,level],
                 [f"corridor_external/{level}/solver/runs/{s}/receipt.json",
                  f"corridor_external/{level}/inputs/{s}/seal.json"])for s in PRIVATE for level in LEVELS}
        run("corridor_external",tasks,1)
        emit.save("corridor_external",receipts())
