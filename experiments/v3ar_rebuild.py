"""Matched moving-scene reconstructions using separately sealed camera graphs."""
from collections import Counter
from hashlib import sha256
import json
import sys
import subprocess
import numpy as np
import cv2

from experiments import v3al_motion as previous
from experiments.v3ar_graph import (REAL, ROOT, OUT, END, GRAPH, estimates, cutoff, read, publish,
                                    digest, known_clock, scope, Video)
from experiments.v3ar_dense import VARIANTS, revised
from experiments.v3af_reference import counts, context, report
from splatgain.v3x_compact import unpack

ARMS = ("known","before",*GRAPH,*VARIANTS)
WORK = ROOT/"fields"
BIN = previous.BIN


def gauge(key, arm):
    common, poses = known_clock()
    variable = (poses["known"] if arm=="known" else estimates(key, arm)
                if arm=="before" or arm in GRAPH else revised(key, arm))
    ids = [int(i) for i in common if i <= cutoff(key)]
    assert len(ids) == (430 if key == "full" else key)
    origin = poses["sensor"][ids[0]]@np.linalg.inv(variable[ids[0]])
    return ids, origin@np.stack([variable[i] for i in ids])


def stage():
    from scipy.spatial.transform import Rotation
    from experiments.v3al_motion import REFERENCE, calibrated
    src = REFERENCE/f"known/external/{REAL}/mav0"
    rows = read(src/"rgb0/data.csv")
    assert rows == read(src/"depth0/data.csv")
    WORK.mkdir(exist_ok=True, parents=True)
    np.save(WORK/"K.npy", calibrated(), allow_pickle=False)
    manifest = []
    for key in END:
        d = WORK/str(key)
        n = 430 if key=="full" else key
        image_rows = rows[:n]
        for channel in ("rgb0","depth0"):
            directory = d/channel
            directory.mkdir(exist_ok=True, parents=True)
            if not (directory/"data").exists():
                (directory/"data").symlink_to(src/channel/"data", target_is_directory=True)
            assert (directory/"data").samefile(src/channel/"data")
            publish(directory,"data",image_rows)
        sensor = sha256()
        for r in image_rows:
            c = cv2.imread(str(src/"rgb0/data"/r["filename"]))[:,:,::-1].copy()
            z = cv2.imread(str(src/"depth0/data"/r["filename"]),-1)
            sensor.update(c.tobytes()+z.astype("<u2").tobytes())
        for arm in ARMS:
            ids, poses = gauge(key,arm)
            assert ids == [int(r["filename"][:6]) for r in image_rows]
            p = d/arm
            p.mkdir(exist_ok=True)
            for channel in ("rgb0","depth0"):
                if not (p/channel).exists():
                    (p/channel).symlink_to(d/channel, target_is_directory=True)
                assert (p/channel).samefile(d/channel)
            records = []
            for h, T in zip(image_rows, poses, strict=True):
                rot = Rotation.from_matrix(T[:3,:3]).as_quat()
                records.append(dict(zip("timestamp px py pz qx qy qz qw".split(),
                            [h["#timestamp [ns]"], *T[:3,3], *rot], strict=True)))
            publish(p,"gt_trajectory", records)
            manifest.append(dict(cut=key, arm=arm, writes=n, last=ids[-1], sensor=sensor.hexdigest(),
                                 camera=digest(p/"gt_trajectory.csv")))
    publish(OUT,"matched_inputs",manifest)


def build(key):
    K = np.load(WORK/"K.npy")
    profile = ",".join(f"{v:.13f}" for v in (K[0,0],K[1,1],K[0,2],K[1,2]))
    folder = WORK/str(key)
    records = []
    for r in read(OUT/"matched_inputs.csv"):
        if r["cut"] != str(key):
            continue
        home = folder/r["arm"]
        target = home/"field.sg16"
        log = home/"complete.json"
        if log.exists():
            q = json.loads(log.read_text())
        else:
            result = json.loads(subprocess.check_output([BIN,"--input",home,"--out",target,
                          "--stride","4","--steps","1","--intrinsics",profile]))
            q = dict(**result, binary=digest(BIN))
            log.write_text(json.dumps(q))
        assert q["binary"] == digest(BIN) and digest(target) == q["map_id"]
        assert q["sensor"] == r["sensor"] and q["camera_csv"] == r["camera"] == digest(home/"gt_trajectory.csv")
        assert q["writes"] == int(r["writes"]) and q["points"] == len(unpack(target.read_bytes()))
        records.append(dict(**r, map_id=q["map_id"], points=q["points"], bytes=q["output_bytes"]))
    assert [r["arm"] for r in records] == list(ARMS)
    assert len({r["points"] for r in records}) == len({r["bytes"] for r in records}) == 1
    publish(folder,"fields",records)
    print("built", key,len(records),records[0]["points"],flush=True)


def panel():
    items = []
    for k in END:
        d = WORK/str(k)
        group = read(d/"fields.csv")
        assert tuple(x["arm"] for x in group) == ARMS
        assert len({x["sensor"] for x in group}) == 1
        for x in group:
            assert x["map_id"] == digest(d/x["arm"]/"field.sg16")
        items.extend(group)
    assert len(items) == 72
    publish(OUT,"fields",items)


def score(key):
    import torch
    from experiments.eth_data import queries
    from experiments.eth_maps import draw, planes, metric, measured, compare, fill, ssim
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.08)
    with scope(), torch.inference_mode():
        v = Video(REAL)
        try:
            if key == "full":
                stream = queries(v, "sensor")
            else:
                from experiments.v3al_score import real_queries
                stream = ((i, x[:3] if x is not None else None)
                          for i,x in real_queries(v, f"sensor_{key}"))
            net = metric()
            folder = WORK/str(key)
            groups = {}
            for q in read(folder/"fields.csv"):
                d = folder/q["arm"]
                assert digest(d/"field.sg16") == q["map_id"]
                field = planes(torch.from_numpy(unpack((d/"field.sg16").read_bytes())).cuda())
                groups[d] = field, [], []
            planned = []
            for i, triple in stream:
                planned.append(i)
                if triple is None:
                    continue
                pose, rgb, z = triple
                gt = z.astype("d")/5000.
                geom, target = measured(z), context(gt)
                for d, (field, rows, batch) in groups.items():
                    image, pred = draw(field, pose, v.K, z.shape)
                    rec = compare(geom,pred,pred)[0]["sg"]
                    shape = counts(gt,pred,target,relaxed=False)
                    assert rec["ok10"] == shape["ok10"]
                    rows.append(dict(index=i, **rec, **{k:value for k,value in shape.items() if k.startswith("r")},
                               channels=rgb.size, sse=int(np.square(rgb.astype("i4")-image).sum(dtype="i8")),
                               ssim=ssim(rgb.astype("f")/255., image.astype("f")/255.)))
                    batch.append((rgb,image))
                    if len(batch)==4:
                        fill(net,batch,rows)
                if len(planned)%25==0:
                    print("planned",key,len(planned),flush=True)
            assert planned == (list(v.queries) if key=="full" else list(range(cutoff(key)+4, cutoff(key)+68, 8)))
            for d, (field, rows, batch) in groups.items():
                if batch:
                    fill(net,batch,rows)
                assert (len(rows)==436 if key=="full" else len(rows) in (7,8))
                publish(d,"views",rows)
                print(key,d.name,len(rows),sum(r["ok10"] for r in rows),flush=True)
        finally:
            v.close()


def stats(group):
    from experiments.v3j_score import summary
    tally = Counter()
    for r in group:
        tally.update(r)
    tally["front"],tally["missing"] = tally["close"],tally["miss"]
    for r in (3,7):
        assert tally[f"r{r}_center"]+tally[f"r{r}_center_outside"]==tally[f"r{r}_ok10"]
    return dict(**summary(group), **{k:v for k,v in report(tally).items() if k.startswith("r")},
                **{f"r{r}_center_outside":tally[f"r{r}_center_outside"] for r in (3,7)})


def collect():
    panel()
    cases, totals, merged = [], [], dict((arm, []) for arm in ARMS)
    for k in END:
        directory = WORK/str(k)
        evidence = []
        for r in read(directory/"fields.csv"):
            path = directory/r["arm"]/"views.csv"
            rows = [{key:float(v) if key.endswith("_m") or key in ("ssim","lpips") else int(v)
                     for key,v in raw.items()} for raw in read(path)]
            values = [(q["index"],q["valid"]) for q in rows]
            if not evidence:
                evidence = values
            assert values == evidence
            cases.append(dict(**r, table=digest(path), **stats(rows)))
            if k=="full":
                assert len(rows)==436
                totals.append(dict(domain="full", arm=r["arm"], **stats(rows)))
            else:
                merged[r["arm"]].extend(rows)
    for arm, rows in merged.items():
        assert len(rows)==len({q["index"] for q in rows})==62
        totals.append(dict(domain="next", arm=arm, **stats(rows)))
    publish(OUT,"cases",cases)
    publish(OUT,"summary",totals)
    print("verified",len(cases),"maps",sum(r["views"] for r in cases),"readouts",flush=True)


if __name__ == "__main__":
    assert __debug__
    cv2.setNumThreads(1)
    cmd = sys.argv[1]
    if cmd in ("stage", "panel", "collect"):
        {"stage":stage, "panel":panel, "collect":collect}[cmd]()
    else:
        k = sys.argv[2] if sys.argv[2]=="full" else int(sys.argv[2])
        assert k in END
        {"score":score, "build":build}[cmd](k)
