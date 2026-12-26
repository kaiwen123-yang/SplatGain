"""Fresh-process map timing on identical prepared PNGs and camera matrices.

No frame scoring is done in this worker. Trial headers are verified by the
controller, which also measures complete process time and competing workloads.
"""
from pathlib import Path
from hashlib import sha256
import sys
import os
import json
import time
import numpy as np
import torch
import cv2
from scipy.spatial.transform import Rotation
from experiments.v3w_data import BASE, DOMAIN, read, publish, digest
from experiments.v3v_writer import transaction, SeedMap, Origins, Ledger, append, camera
from splatgain.v3x_map import sensors, load_model, materialize
from splatgain.v3x_color import stats, update
from splatgain.v3x_compact import pack,unpack
from splatgain.real.sequence import Frame

SOURCE = DOMAIN["smooth"]


def prepared(s):
    d = SOURCE/"external"/s/"mav0"
    rgb,depth = (read(d/k/"data.csv") for k in ("rgb0","depth0"))
    camera_rows = read(d/"gt_trajectory.csv")
    assert rgb==depth and len(rgb)==len(camera_rows)
    K = np.array([[131.25,0.,79.625],[0.,131.25,59.625],[0.,0.,1.]])
    records = {int(r["index"]):r for r in read(SOURCE/"tracks"/(s+".csv")) if r["T_wc"] and int(r["index"])%8==0}
    keys, stamps, poses, images, depths = [],[],[],[],[]
    h = sha256()
    for item,q in zip(rgb,camera_rows,strict=True):
        name = item["filename"]
        i = int(name.split(".")[0])
        track = records[i]
        stamp = float(track["rgb_time"])
        assert int(q["timestamp"])==int(item["#timestamp [ns]"])==round(stamp*1.e9)
        T = np.array(json.loads(track["T_wc"]))
        assert np.allclose(T[:3,3],[float(q[t]) for t in ("px","py","pz")],atol=1.e-10,rtol=0.)
        R = Rotation.from_quat([float(q[t]) for t in ("qx","qy","qz","qw")]).as_matrix()
        assert np.allclose(T[:3,:3],R,atol=1.e-8,rtol=0.)
        c = cv2.imread(str(d/"rgb0/data"/name),1)[:,:,::-1].copy()
        z = cv2.imread(str(d/"depth0/data"/name),-1)
        assert z.shape==(120,160) and z.dtype==np.uint16
        h.update(c.tobytes()+z.astype("<u2").tobytes())
        keys.append(i)
        stamps.append(stamp)
        poses.append(T)
        images.append(c)
        depths.append(z)
    ref, = read(d.parent/"verified.csv")
    assert h.hexdigest()==ref["sensor"] and keys==list(records)
    return (np.stack(depths),np.stack(images),np.stack(poses),K),keys,stamps,ref


def cpu_field(raw,keys,stamps,arm):
    frames = [Frame(str(k),t,raw[3],T,c.astype("f")/255.,z.astype("f")/5000.)
              for k,t,T,c,z in zip(keys,stamps,raw[2],raw[1],raw[0],strict=True)]
    state = SeedMap(max_additions=3072)
    ledger,book = Ledger(),Origins()
    for j,fr in enumerate(frames):
        if arm=="fusion":
            state.update(fr)
            continue
        if j and not j%2:
            continue
        old = state
        state = append(old,ledger,book,keys[j],fr)
        if not j:
            prev = fr
            continue
        mid = frames[j+1] if j+1<len(frames) else None
        end = frames[j+2] if j+2<len(frames) else None
        state,_,_,_,edit = transaction(old,state,book,ledger,fr,prev,mid,end,None,"anchor")
        if mid is not None:
            prev = camera(mid,edit["delta"])
            state = append(state,ledger,book,keys[j+1],prev)
    assert state.frames==len(keys)
    return state


def trial(s,arm,dest):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    is_gpu = arm not in ("fusion","anchor")
    net = None
    if is_gpu:
        torch.cuda.set_per_process_memory_fraction(.09)
        if arm=="attention":
            net = load_model(BASE/"wide/fit/attention_11/model.pt")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    # A prepared-input stopwatch excludes program/weight startup, which is in process_s.
    start = time.perf_counter()
    raw,keys,stamps,ref = prepared(s)
    loaded = time.perf_counter()
    if not is_gpu:
        state = cpu_field(raw,keys,stamps,arm)
        points = len(state.counts)
        mapped = time.perf_counter()
        path = dest/"map.npz"
        state.save(path)
        with path.open("rb+") as f:
            os.fsync(f.fileno())
        saved = time.perf_counter()
        original, = read(SOURCE/f"maps/{s}/{arm}_0/sealed.csv")
        identity = state.fingerprint
        assert identity==original["output_sha"]==SeedMap.load(path).fingerprint
    else:
        data = sensors(raw)
        film, _ = materialize(data,3,net,0,batch=10)
        # The fast arm uses the same visibility objective but one update, with no
        # final objective audit in the timed path. Store query results separately.
        rounds = 3 if arm in ("photo","attention") else 1 if arm=="once" else 0
        color = film[:,11:].contiguous()
        prior = color
        samples = torch.arange(len(data.T),device=data.T.device)
        for _ in range(rounds):
            _,grad,bound = stats(film,color,data,samples,mode="uniform",robust_scale=None,batch=8)
            color = update(color,prior,grad,bound,.025)
        if rounds:
            film = torch.cat([film[:,:11],color],1)
        points = len(film)
        torch.cuda.synchronize()
        mapped = time.perf_counter()
        path = dest/"field.sg16"
        blob = pack(film.cpu().numpy())
        with path.open("xb") as f:
            f.write(blob)
            f.flush()
            os.fsync(f.fileno())
        saved = time.perf_counter()
        assert np.isfinite(unpack(path.read_bytes())).all()
        identity = digest(path)
    rec = dict(sensor=ref["sensor"],track=ref["track"],writes=len(keys),points=points,
               output_bytes=path.stat().st_size,map_id=identity,
               load_s=loaded-start,compute_s=mapped-loaded,publish_s=saved-mapped,
               prepared_s=saved-start,peak_allocated=torch.cuda.max_memory_allocated() if is_gpu else 0)
    (dest/"measurement.json").write_text(json.dumps(rec))
    print(arm,s,rec,flush=True)


if __name__=="__main__":
    trial(sys.argv[1],sys.argv[2],Path(sys.argv[3]))
