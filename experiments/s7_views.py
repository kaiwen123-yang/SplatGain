"""Re-render the S6 fixed-two paths and inspect object, edge and color outcomes.

Images never enter a public receipt. Optional thumbnails are for local playback.
"""
from argparse import ArgumentParser
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from experiments.s7_delivery import ROOMS, SEEDS, base_states, receipts, replay
from splatgain.real.metrics import _edges

NAMES = ("Bonn 纸箱", "桌面小物体", "走廊恐龙", "厨房自行车", "会议室模型")


def measures(z, rgb, q):
    truth = q.depth.astype(float)
    valid = truth > 0
    if z.shape != valid.shape or rgb.shape != q.rgb.shape or not np.isfinite(rgb).all():
        raise ValueError("unpaired render or invalid colors")
    edge = _edges(q.depth, valid, .1)
    gap = np.abs(z-truth)
    sse = np.square(rgb-q.rgb).sum(axis=2)
    obj = None if q.mask is None else valid & q.mask
    stats = dict(sse=float(sse.sum()), channels=rgb.size)
    for name, area in (("all", valid), ("edge", edge), ("obj", obj)):
        if area is None:
            stats.update({name+"_"+k: "" for k in ("rays","ok10","ok5","ok2","near","miss","sse")})
            continue
        stats[name+"_rays"] = int(area.sum())
        for cm in (10,5,2):
            stats[f"{name}_ok{cm}"] = int((area & (gap <= cm/100)).sum())
        stats[name+"_near"] = int((area & (z < truth-.10)).sum())
        stats[name+"_miss"] = int((area & ~np.isfinite(z)).sum())
        stats[name+"_sse"] = float(sse[area].sum())
    return stats, (valid & (gap<=.1)).astype(np.int8)


def preview(path, rgb, difference, mask):
    from PIL import Image
    # Separate categorical map. No dilation or interpolation on the ray labels.
    img = Image.fromarray(np.rint(255*np.clip(rgb,0,1)).astype(np.uint8))
    img.save(path.with_suffix(".jpg"), quality=88)
    if difference is not None:
        labels = (difference+1).astype(np.uint8)
        if mask is not None:
            labels[(difference == 0) & mask] = 3
        tiles = Image.fromarray(labels)
        tiles.putpalette([255,110,84, 17,27,41, 64,232,196, 74,88,110])
        tiles.save(path.with_suffix(".png"))


def run(work, backend, gallery=None):
    from experiments.s4_deadline import frames
    rows = []
    index = []
    for n, title in zip(ROOMS, NAMES, strict=True):
        docs = receipts(n)
        seq, items, origin, factor = frames(n,work)
        base, track = base_states(items)
        logs = {"keep": docs["follow11"]["arms"]["keep"], "strong": docs["budget11"]["arms"]["strong"]}
        for s in SEEDS:
            logs.update(docs[f"follow{s}"]["arms"])
        if any(arm["centres"] != track for arm in logs.values()):
            raise ValueError("trajectory or geometry mismatch")
        paths = {k:replay(base,v,k)[0][2::3] for k,v in logs.items()}
        item = dict(label=title, room=n, samples=[], queries=[])
        if gallery:
            for frame in seq.info["frames"]:
                src = Path(os.path.relpath(seq.file(frame["rgb"]), gallery)).as_posix()
                item["samples"].append([frame["id"], frame["timestamp"]-seq.info["frames"][0]["timestamp"],
                                        frame["role"], src])
        for i, q in enumerate(seq.scoring()):
            if sum(f.time < q.time for f in items) != 3*i+3:
                raise ValueError("query timing mismatch")
            pose = np.linalg.solve(origin, q.pose)
            pose[:3,3] *= factor
            entry = {"uid":q.uid}
            for clock, at in (("arrival",i), ("final",-1)):
                data = entry[clock] = {}
                for key, fields in paths.items():
                    field = fields[at]
                    img = backend(field, q.K, pose, q.size)[0]
                    z = np.where(img[...,5]>0, img[...,5], np.inf)
                    m, good = measures(z, img[...,:3], q)
                    expected = logs[key][clock]["per_view"][i]
                    if expected != [q.uid, m["all_ok10"], m["all_ok5"], len(field["ids"])]:
                        raise ValueError(f"view drift {n} {key} {clock} {q.uid}")
                    if key=="keep":
                        anchor = good
                    diff = good - anchor
                    rows.append(dict(room=n, query=q.uid, clock=clock, arm=key,
                                     repair=int((diff>0).sum()), harm=int((diff<0).sum()), **m))
                    if gallery and (key in ("keep","strong") or key.endswith("_11")):
                        stem = f"{n}_{q.uid}_{clock}_{key}"
                        preview(gallery/stem,img[...,:3],None if key=="keep" else diff,q.mask)
                        data[key] = [stem, int(diff.sum()), m["edge_ok10"], m["obj_ok10"],
                                     float(-10*np.log10(m["sse"]/m["channels"])),
                                     int((diff>0).sum()), int((diff<0).sum())]
            item["queries"].append(entry)
        for key in logs:
            for clock in ("arrival","final"):
                part = [r for r in rows if r["room"]==n and r["arm"]==key and r["clock"]==clock]
                db = -10*np.log10(sum(r["sse"] for r in part)/sum(r["channels"] for r in part))
                if abs(db-logs[key][clock]["psnr_db"]) > 1.e-6:
                    raise ValueError(f"color mismatch {n} {key}")
        index.append(item)
        print(n, len(rows), flush=True)
    if gallery:
        write_gallery(gallery, index)
    return rows


def write_gallery(folder, index):
    template = Path(__file__).with_name("s7_gallery.html").read_text(encoding="utf8")
    if (template.count("__DATA__") != 1 or len(index) != len(ROOMS)
            or any(len(c["samples"]) != 4*len(c["queries"]) for c in index)):
        raise ValueError("incomplete preview")
    for c in index:
        for query, group in zip(c["queries"], c["samples"][3::4], strict=True):
            if group[0] != query["uid"] or group[2] != "query":
                raise ValueError("misaligned preview")
    payload = json.dumps(index, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    (folder/"index.html").write_text(template.replace("__DATA__", payload), encoding="utf8")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT/"work")
    parser.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    parser.add_argument("--gallery", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    if a.output.exists():
        parser.error("choose a new CSV")
    if a.gallery:
        if not a.gallery.resolve().is_relative_to((ROOT/"work").resolve()):
            parser.error("local preview must be under work/")
        a.gallery.mkdir(parents=True, exist_ok=False)
    import cv2
    import torch
    from splatgain.tiled import Tiled
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    result = run(a.work, Tiled(a.device), a.gallery)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x",encoding="utf8",newline="") as stream:
        w = csv.DictWriter(stream,fieldnames=list(result[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(result)
