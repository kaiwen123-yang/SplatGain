"""Local playback of frozen-map pre-alignment. Verify every map before display.

For research use with the corresponding RGB-D data. Images remain under work/.
Only a table of counts is intended for sharing.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s8_joint import Tiled, inputs, low, readout, setup
from experiments.s9_report import ROOMS, read, save
from experiments.s7_views import measures, preview
from splatgain.seedmap import SeedMap

MODES = ("standard","local_pass","spread_pass")


def run(folder, work, room, gallery):
    items = inputs(work, room)
    trace = read(folder/f"prealign_events_{room}.csv")
    expected = {(r["arm"],r["query"]):r for r in read(folder/f"prealign_scores_{room}.csv")
                if r["clock"]=="final"}
    paths = {}
    for arm in MODES:
        model = SeedMap(max_additions=3072)
        for f,e in zip(items,[r for r in trace if r["arm"]==arm],strict=True):
            model.update(low(f,np.array(json.loads(e["write_pose"]))))
            if f.uid!=e["uid"] or model.fingerprint!=e["state"]:
                raise ValueError(f"wrong map or image at {f.uid}")
        paths[arm] = {k:v.numpy() for k,v in vars(model.field).items()}
    seq, pose = readout(work,room,items)
    render = Tiled("cpu")
    rows = []
    for q in seq.scoring():
        if gallery:
            preview(gallery/f"{room}_{q.uid}_observed",q.rgb,None,None)
        for arm, field in paths.items():
            image = render(field,q.K,pose(q.pose),q.size)[0]
            z = np.where(image[...,5]>0, image[...,5],np.inf)
            m, ok = measures(z,image[...,:3],q)
            if any(str(m[k])!=expected[arm,q.uid][k] for k in m if "sse" not in k):
                raise ValueError("geometry readout mismatch")
            if arm=="standard":
                control = ok
            diff = ok-control
            if gallery:
                preview(gallery/f"{room}_{q.uid}_{arm}",image[...,:3],diff,q.mask)
            bins = np.split(diff,3,axis=0)
            rows.append(dict(room=room,query=q.uid,arm=arm,
                top=int(bins[0].sum()),middle=int(bins[1].sum()),bottom=int(bins[2].sum()),
                total=int(diff.sum()),object_net="" if q.mask is None else int(diff[q.mask].sum()),
                repaired=int((diff>0).sum()),damaged=int((diff<0).sum())))
        print(room,q.uid,flush=True)
    return rows


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=ROOT/"results/s9")
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--gallery",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("rooms",nargs="+",choices=ROOMS)
    a = p.parse_args()
    if a.output.exists():
        p.error("new receipt required")
    if a.gallery:
        if not a.gallery.resolve().is_relative_to((ROOT/"work").resolve()):
            p.error("keep local images under work/")
        a.gallery.mkdir(exist_ok=False,parents=True)
    setup()
    result = []
    for name in a.rooms:
        result.extend(run(a.source,a.work,name,a.gallery))
    save(a.output,result)
