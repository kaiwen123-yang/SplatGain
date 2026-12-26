"""Time native RGB-D-to-SG16 chains. Pose scoring happens only after every field in a run is sealed."""
from hashlib import sha256
from pathlib import Path
import json
import os
import subprocess
import sys
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from splatgain.v3.tum import pairs,verify_track,poses,role
from splatgain.v3.trajectory import evaluate
from splatgain.v3x_compact import unpack
from experiments.v3h_stream_report import read,publish
from experiments.v3h_render import digest

ROOT = Path(os.environ["BASE"])
INPUT = ROOT/"run/data"
FAST = ROOT/"faster"
PUB = Path(__file__).resolve().parents[1]/"results/v3ad"
DEV = ("1_desk","1_desk2","1_xyz","1_room")
CONDITIONS = {"orb8":(8,512,"orb"),"orb4":(4,512,"orb"),"orb2":(2,512,"orb"),
              "orb_dense":(8,960,"orb"),"sift8":(8,640,"sift")}


def directory(variant):
    if variant not in CONDITIONS:
        raise ValueError(variant)
    dest = FAST/variant
    dest.mkdir(exist_ok=True,parents=True)
    if not (dest/"data").exists():
        (dest/"data").symlink_to(INPUT,target_is_directory=True)
    assert (dest/"data").samefile(INPUT)
    (dest/"tracks").mkdir(exist_ok=True)
    (dest/"external").mkdir(exist_ok=True)
    return dest


def source_folder(s,stride):
    source = FAST/"even" if stride<8 and s!="1_desk" else INPUT
    return source/f"rgbd_dataset_freiburg{s}"


def check(stage,s,h):
    src = source_folder(s,int(h["stride"]))
    raw,info = pairs(src)
    records = read(stage/"registration.csv")
    assert len(records)==int(h["sampled"])
    assert len(raw)==int(h["pairs"]) and len(raw[::8])==int(h["scheduled"])
    stride = int(h["stride"])
    assert [int(r["index"]) for r in records]==list(range(0,len(raw),stride))
    accepted = {}
    for row in records:
        i = int(row["index"])
        t,d,_ = raw[i]
        assert role(i,40)=="sensor" and (float(row["rgb_time"]),float(row["depth_time"]))==(t,d)
        if row["located"]=="1":
            T = np.eye(4)
            T[:3,3] = [float(row["p"+k]) for k in "xyz"]
            T[:3,:3] = Rotation.from_quat([float(row["q"+k]) for k in "xyzw"]).as_matrix()
            assert np.isfinite(T).all()
            accepted[i] = T
        else:
            assert row["located"]=="0" and all(not row[k] for k in ("px","py","pz","qx","qy","qz","qw"))
    assert len(accepted)==int(h["located"]) and np.allclose(accepted[0],np.eye(4))
    stream = stage/"mav0"
    scheme = read(stream/"rgb0/data.csv")
    cameras = read(stream/"gt_trajectory.csv")
    assert scheme==read(stream/"depth0/data.csv")
    ids = [k for k in accepted if k%8==0]
    assert len(ids)==int(h["writes"])==len(scheme)==len(cameras)
    check = sha256()
    for k,a,p in zip(ids,scheme,cameras,strict=True):
        name = f"{k:06d}.png"
        assert a["filename"]==name and int(p["timestamp"])==int(a["#timestamp [ns]"])==round(raw[k][0]*1.e9)
        sensor = json.loads(raw[k][2])
        rgb = cv2.imread(str(src/sensor["rgb"]))[1::4,1::4]
        depth = cv2.imread(str(src/sensor["depth"]),-1)[1::4,1::4]
        assert np.array_equal(rgb,cv2.imread(str(stream/"rgb0/data"/name)))
        assert np.array_equal(depth,cv2.imread(str(stream/"depth0/data"/name),-1))
        check.update(rgb[:,:,::-1].tobytes()+depth.astype("<u2").tobytes())
        record = records[k//stride]
        assert all(record[c]==p[c] for c in ("px","py","pz","qx","qy","qz","qw"))
    assert check.hexdigest()==h["sensor"]
    return raw,accepted


def launch(s,variant,threads=12):
    d = directory(variant)
    target = d/"external"/s
    receipt = target/"chain.csv"
    tracker,mapper = FAST/"sgtrack",ROOT/"native/sgmap"
    if receipt.exists():
        old, = read(receipt)
        assert old["tracker"]==digest(tracker) and old["mapper"]==digest(mapper)
        assert old["map_id"]==digest(target/"field.sg16") and old["track"]==digest(d/f"tracks/{s}.csv")
        return old
    if target.exists():
        raise RuntimeError("unverified partial run")
    stride,cap,feature = CONDITIONS[variant]
    root = source_folder(s,stride)
    env = dict(os.environ,OMP_NUM_THREADS=str(threads),OMP_WAIT_POLICY="PASSIVE",
              OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
    cmd1 = [tracker,"--input",root,"--out",target,"--stride",str(stride),"--method",feature,
            "--features",str(cap),"--threads",str(threads)]
    dest = target/"field.sg16"
    cmd2 = [mapper,"--input",target/"mav0","--out",dest,"--stride","4","--steps","1"]
    start = time.perf_counter()
    trace = subprocess.check_output(cmd1,env=env)
    mid = time.perf_counter()
    output = subprocess.check_output(cmd2,env=env)
    stop = time.perf_counter()
    front,back = json.loads(trace),json.loads(output)
    assert front["writes"]==back["writes"] and back["camera_csv"]==digest(target/"mav0/gt_trajectory.csv")
    assert back["map_id"]==digest(dest) and back["points"]==len(unpack(dest.read_bytes()))
    summary = dict(scene=s,variant=variant,threads=threads,stride=stride,cap=cap,feature=feature,**front,
                   front_process_s=mid-start,mapper_process_s=stop-mid,total_process_s=stop-start,
                   sensor=back["sensor"],map_id=back["map_id"],points=back["points"],size=back["output_bytes"],
                   tracker=digest(tracker),mapper=digest(mapper),raw_path_sha=digest(target/"registration.csv"))
    raw,cameras = check(target,s,summary)
    rows = []
    for i,(t,z,_) in enumerate(raw):
        if role(i,40)=="query":
            continue
        label = "accepted" if i in cameras else "missing" if i%stride==0 else "unused"
        rows.append(dict(index=i,rgb_time=t,depth_time=z,status=label,
                    T_wc=json.dumps(cameras[i].tolist(),separators=(",",":")) if i in cameras else ""))
    assert set(verify_track(raw,rows))==set(cameras)
    publish(d/"tracks",s,rows)
    summary["track"] = digest(d/f"tracks/{s}.csv")
    publish(target,"chain",[summary])
    print(s,variant,front["writes"],front["scheduled"],front["connected"],
          round(mid-start,4),round(stop-mid,4),flush=True)
    return summary


def measure(s,variant):
    root = directory(variant)
    src = root/"data"/("rgbd_dataset_freiburg"+s)
    raw,meta = pairs(src)
    estimated = verify_track(raw,read(root/"tracks"/(s+".csv")))
    ref = poses(src,[v[0] for v in raw])
    prior = verify_track(raw,read(ROOT/f"smooth/tracks/{s}.csv"))
    result = []
    for mode,track in (("all",estimated),("shared",estimated),("earlier",prior)):
        keys = [i for i in sorted(track) if i%8==0 and raw[i][0] in ref and
                        (mode=="all" or i in prior and i in estimated)]
        if len(keys)<2:
            raise ValueError("insufficient anchored observations")
        actual = np.stack([track[k] for k in keys])
        reference = np.stack([ref[raw[k][0]] for k in keys])
        rel = actual[0]@np.linalg.inv(reference[0])@reference
        delta = np.linalg.solve(rel,actual)
        error = np.linalg.norm(delta[:,:3,3],axis=1)
        result.append(dict(scene=s,variant=variant,mode=mode,count=len(keys),first=keys[0],last=keys[-1],
                     **evaluate(actual,reference),anchor_cm=100.*np.mean(error**2)**.5,
                     median_deg=float(np.rad2deg(np.median(Rotation.from_matrix(delta[:,:3,:3]).magnitude())))))
    return result


if __name__=="__main__":
    cv2.setNumThreads(1)
    PUB.mkdir(exist_ok=True,parents=True)
    for key in sys.argv[1:] or CONDITIONS:
        items = [launch(s,key) for s in DEV]
        publish(PUB,key+"_chain",items)
        diagnostics = [row for s in DEV for row in measure(s,key)]
        publish(PUB,key+"_poses",diagnostics)
        print(key,[(t["count"],round(t["anchor_cm"],2)) for t in diagnostics if t["mode"]=="all"],flush=True)
