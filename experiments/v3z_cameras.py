"""Matched admission of estimated write poses and reference-only write poses for diagnosis."""
from pathlib import Path
import sys
import os
import json
import numpy as np
from experiments.v3z_protocol import DEV,OUT,DOMAIN,PUB,read,publish,digest
from experiments.v3l_external import run
from experiments.v3z_audit import compare
from splatgain.v3.tum import pairs,poses,verify_track

MAIN = OUT/"spatial"
TRACKS = ("estimated","reference")


def prepare(s):
    raw = DOMAIN["smooth"]
    folder = raw/f"data/rgbd_dataset_freiburg{s}"
    seq,_ = pairs(folder)
    source = read(raw/f"tracks/{s}.csv")
    original = verify_track(seq,source)
    timeline = {i:original[i] for i in sorted(original) if i%8==0}
    chosen_times = [seq[i][0] for i in timeline]
    # Match with all original pairing times to preserve the established one-to-one clock.
    truth = poses(folder,[r[0] for r in seq])
    match = {i:truth[t] for i,t in zip(timeline,chosen_times,strict=True) if t in truth}
    assert min(match)==0 and np.allclose(timeline[0],np.eye(4))
    supplied = {i:np.linalg.solve(match[0],q) for i,q in match.items()}
    for key in TRACKS:
        work = MAIN/key
        for k in ("tracks","external","maps","scores"):
            (work/k).mkdir(parents=True,exist_ok=True)
        if not (work/"data").exists():
            (work/"data").symlink_to((raw/"data").resolve())
        assert (work/"data").samefile(raw/"data")
        records = []
        for item in source:
            i = int(item["index"])
            row = dict(item)
            row["T_wc"] = ""
            if i in match:
                row["T_wc"] = (item["T_wc"] if key=="estimated" else json.dumps(supplied[i].tolist(),separators=(",",":")))
            records.append(row)
        assert list(verify_track(seq,records))==list(match)
        publish(work/"tracks",s,records)
    print(s,len(timeline),len(match),flush=True)


def external(s):
    prepare(s)
    reports = []
    for key in TRACKS:
        base = MAIN/key
        out = base/"external"/s
        source = DOMAIN["smooth"]/"external"/s
        orig, = read(source/"verified.csv")
        table = read(base/"tracks"/(s+".csv"))
        selected = [x for x in table if x["T_wc"]]
        if key=="estimated" and len(selected)==int(orig["writes"]):
            # Reuse the exact original external map. Only one row per successful write is needed.
            previous = read(DOMAIN["smooth"]/f"tracks/{s}.csv")
            assert selected==[x for x in previous if x["T_wc"] and int(x["index"])%8==0]
            if not out.exists():
                out.symlink_to(source)
            assert out.samefile(source)
        else:
            run(base,Path(os.environ["GOENV"]),s)
        a, = read(out/"verified.csv")
        control = compare(out/"mav0/gt_trajectory.csv",out/"goRun/gt_trajectory.csv-gs.csv")
        assert control["rows"]==int(a["writes"])==len(selected)
        assert max(control["max_m"],control["max_rad"])<1.e-6
        reports.append(dict(scene=s,mode=key,writes=len(selected),original_writes=orig["writes"],
                    sensor=a["sensor"],camera=digest(base/"tracks"/(s+".csv")),external_camera=a["track"],
                    external_map=a["sha"],reused=int(out.is_symlink()),max_m=control["max_m"],max_rad=control["max_rad"]))
    assert reports[0]["sensor"]==reports[1]["sensor"]
    publish(MAIN,s+"_controls",reports)


if __name__=="__main__":
    for s in DEV:
        external(s)
    rows = sum((read(MAIN/f"{s}_controls.csv") for s in DEV),[])
    assert len(rows)==8 and sum(int(u["writes"]) for u in rows)==796
    publish(PUB,"detail_inputs",rows)
