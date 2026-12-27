"""Held-out surface tests. Read all real fields, including arm-specific pose submissions."""
from collections import Counter
from statistics import mean
from types import SimpleNamespace
import sys

import cv2
import numpy as np

from experiments.v3bx_input import SPECS, SCENES, load, low, relative, bonn_depth, sensor_image
from experiments.v3bx_build import PANEL, where, OUT, ARMS, read, publish, digest, artifact, unpack
from experiments.v3bx_metrics import evidence, masks, changes, masked_shape, rates
from experiments.v3af_reference import context, counts, report
from experiments.v3ag_audit import QUALITY

WATCH = (*QUALITY, "ok5_pct", "close_pct", "distant_pct", "capped_cm", "r3_ok10_pct",
         "r3_side_false_pct", "r3_three_shape_pct", "r7_three_shape_pct",
         "object_ok2_pct", "object_ok5_pct", "object_ok10_pct", "object_close_pct", "object_miss_pct",
         "object_r3_pct", "object_r7_pct", "background_ok10_pct", "ring_ok10_pct", "ring_close_pct",
         "common_ref_ok10_pct", "common_sensor_ok10_pct", "unsupported_ok10_pct", "single_ok10_pct",
         "multiple_ok10_pct", "conflict_ok10_pct")


def prepare(s, m):
    from experiments.v3l_score import measured

    loc = where(s,m)
    src, frames = load(s)
    header, = read(loc/"verified.csv")
    assert header in read(OUT/"inputs.csv") and (OUT/"maps.csv").is_file()
    K = np.asarray(frames[0]["K"],dtype="d")
    k = low(K)
    scale = float(header["camera_scale"])
    origin = frames[0]["T_wc"]
    poses, depths = [], []
    for r in read(loc/"mav0/depth0/data.csv"):
        f = frames[int(r["filename"][:6])//8]
        assert f["role"]=="map"
        poses.append(relative(origin, f["T_wc"], scale))
        image = cv2.imread(str(loc/"mav0/depth0/data"/r["filename"]), -1)
        assert image.shape == (120,160) and image.dtype == np.uint16
        depths.append(image.astype("d")/5000.)
    assert len(poses)==int(header["writes"])
    probes=[]
    for i,r in enumerate(frames):
        if r["role"]!="query":
            continue
        assert i%4==3 and "depth" not in r
        T = relative(origin, r["T_wc"], scale)
        if s=="bonn":
            ref = np.load(src/r["reference"],allow_pickle=False).astype("d")
            assert r["reference_scale"]==1.
            sensor = bonn_depth(src,r)
            mask, votes = None, None
        else:
            assert r["reference_scale"]==256.
            ref = sensor_image(src,r["reference"]).astype("d")/256.
            name = r["reference"].replace("ground_truth_depth","depth")
            sensor = None if s in ("office","meeting") else sensor_image(src,name).astype("d")/1000.
            raw = cv2.imread(str(src/r["mask"]),-1)
            if raw.ndim==3:
                assert np.array_equal(raw[:,:,0],raw[:,:,1]) and np.array_equal(raw[:,:,0],raw[:,:,2])
                raw=raw[:,:,0]
            assert raw.shape==(480,640) and np.isin(raw,[0,255]).all()
            mask = raw!=0
            votes = evidence(ref,mask,K,T,depths,poses,k)
        assert ref.shape==(480,640) and np.isfinite(ref).all() and ref.min()>=0.
        q=SimpleNamespace(pose=T,K=K.copy(),rgb=sensor_image(src,r["rgb"],True),depth=ref)
        probes.append((i,q,measured(q),context(ref),sensor,mask,masks(ref,mask,sensor,votes)))
    assert len(probes)==SPECS[s]//4
    return probes


def score(s,m):
    import torch
    from experiments.v3l_score import render,field
    from experiments.v3x_export import metric,planes,ssim,summary,fill,compare
    torch.cuda.set_per_process_memory_fraction(.07)
    torch.set_num_threads(1)
    group = [r for r in read(OUT/"maps.csv") if (r["scene"],r["mode"])==(s,m)]
    assert tuple(r["arm"] for r in group) == ARMS
    probes = prepare(s,m)
    net=metric()
    result={}
    baseline={}
    loc=where(s,m)
    with torch.inference_mode():
        for row in sorted(group,key=lambda r:r["arm"]!="compact"):
            a=row["arm"]
            p=loc/a
            f=artifact(p,a)
            assert digest(f)==row["map_id"]
            cloud=field(p,True)[0] if a=="go" else planes(torch.from_numpy(unpack(f.read_bytes())).cuda())
            records, samples, total=[],[],Counter()
            for i,q,geom,shape,sensor,obj,zones in probes:
                rgb,z=render(cloud,q)
                if a=="compact":
                    baseline[i]=z.copy()
                stats=compare(geom,z,z)[0]["sg"]
                tri=counts(q.depth,z,shape,relaxed=False)
                assert stats["ok10"]==tri["ok10"] and stats["valid"]==tri["valid"]
                extra=changes(q.depth,sensor,z,baseline[i],zones)
                for radius in (3,7):
                    n,h=masked_shape(shape[1][radius],z,obj)
                    extra[f"object_r{radius}_count"]=n
                    extra[f"object_r{radius}_hits"]=h
                target=q.rgb
                records.append(dict(index=i,**stats,**{k:v for k,v in tri.items() if k.startswith("r")},**extra,
                    channels=target.size,sse=int(np.square(rgb.astype("i4")-target).sum(dtype="i8")),
                    ssim=ssim(target.astype("f")/255.,rgb.astype("f")/255.)))
                samples.append((target,rgb))
                if len(samples)==6:
                    fill(net,samples,records)
            if samples:
                fill(net,samples,records)
            for r in records:
                total.update(r)
            total["front"],total["missing"]=total["close"],total["miss"]
            publish(p,"views",records)
            entry=dict(scene=s,mode=m,arm=a,map_id=row["map_id"],table=digest(p/"views.csv"),**summary(records),
                       **{k:v for k,v in report(total).items() if k.startswith("r")},**rates(total))
            result[a]=entry
            print(s,m,a,entry["ok10_pct"],entry["object_ok10_pct"],entry["lpips"],flush=True)
    publish(loc,"scores",[result[a] for a in ARMS])


def collect():
    rows=[]
    index={(r["scene"],r["mode"],r["arm"]):r for r in read(OUT/"maps.csv")}
    for s,m in PANEL:
        loc=where(s,m)
        group=read(loc/"scores.csv")
        assert tuple(r["arm"] for r in group)==ARMS
        for r in group:
            assert s==r["scene"] and m==r["mode"] and r["map_id"]==index[s,m,r["arm"]]["map_id"]
            assert r["table"]==digest(loc/r["arm"]/"views.csv")
        rows+=group
    for s in SCENES:
        for k in ("views","valid","object_n","common_ref_n","common_sensor_n","object_r3_count","object_r7_count"):
            assert len({r[k] for r in rows if r["scene"]==s})==1
    assert len(rows)==162 and sum(int(r["views"]) for r in rows)==1188
    macro=[]
    for a in ARMS:
        for panel,scenes in (("main",SCENES),("main_vista",SCENES[1:]),("quarter",SCENES[1:]),("unit",SCENES[1:])):
            group=[r for r in rows if r["scene"] in scenes and r["arm"]==a and r["mode"]==panel.split("_")[0]]
            assert len(group)==len(scenes)
            row=dict(arm=a,panel=panel,scenes=len(scenes))
            for key in WATCH:
                vals=[float(r[key]) for r in group if r[key]!=""]
                row[key]=mean(vals) if vals else ""
                row[key+"_n"]=len(vals)
            macro.append(row)
    publish(OUT,"scores",rows)
    publish(OUT,"summary",macro)
    print("read",len(rows),sum(int(r["views"]) for r in rows),flush=True)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    if sys.argv[1:]==["collect"]:
        collect()
    else:
        assert tuple(sys.argv[1:]) in PANEL
        score(*sys.argv[1:])
