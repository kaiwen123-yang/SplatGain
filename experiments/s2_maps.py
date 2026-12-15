"""Verify existing 4/3072 prefixes and build only the two missing map streams."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src"),str(ROOT/"experiments")]
from experiments.s2_inputs import ROOMS,FOLDS,OUT,write
from experiments.s1_hires_input import Sequence,prepare,digest
from experiments.s1_lattice import Lattice


def build(seq,folder):
    folder.mkdir(parents=True,exist_ok=False)
    mapper = Lattice(4,3072,False)
    frames = seq.mapping()
    origin = frames[0].pose[:3,3]
    events,inputs = [],[]
    for i,f in enumerate(frames,1):
        frame,key = prepare(f,origin,.256)
        inputs.append(key)
        rec = mapper.update(frame)
        events.append(rec)
        if i%3:
            continue
        vals = {k:v.numpy() for k,v in vars(mapper.field).items()}
        rec["field_hash"] = digest(*vals.values())
        if i==len(frames):
            mapper.save(folder/"final.npz")
        else:
            with (folder/f"prefix_{i}.npz").open("xb") as fh:
                np.savez(fh,center=vals["center"],rgb=vals["rgb"])
    return dict(manifest=seq.sha,inputs=inputs,events=events,state=mapper.fingerprint,factor=.256)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("choose a new receipt")
    torch.set_num_threads(1)
    info = json.loads((OUT/"split.json").read_bytes())
    checked = {}
    reference = json.loads((ROOT/"results/s1/lattice/fixed3072.json").read_bytes())["clips"]
    for name in (*FOLDS,"meeting","office"):
        seq = Sequence(args.work/ROOMS[name]/"sequence.json",1)
        if name in FOLDS:
            folder = args.work/"s1/lattice01/fixed3072"/name
            report = json.loads((folder/"record.json").read_bytes())
            for k in ("state","inputs","manifest","events"):
                if report[k]!=reference[name][k]:
                    raise ValueError("original C map changed")
        else:
            folder = args.work/"s2/maps"/name
            if name=="office" and any(seq.file(q["reference"]).exists() for q in seq.queries):
                print("replay after unblinding: only map assets will be opened")
            report = build(seq,folder)
        expected = (info[name] if name=="office" else info["clips"][name])["manifest"]
        if report["manifest"]!=expected or seq.sha!=expected:
            raise ValueError("changed manifest")
        checked[name] = dict(manifest=seq.sha,inputs=report["inputs"],state=report["state"],
            factor=report["factor"],events=[dict(uid=e["uid"],added=e["added"],points=e["points"],
            field_hash=e.get("field_hash")) for e in report["events"]])
        print(name,len(report["events"]),report["events"][-1]["points"])
    write(args.output,dict(clips=checked,split=sha256((OUT/"split.json").read_bytes()).hexdigest()))
