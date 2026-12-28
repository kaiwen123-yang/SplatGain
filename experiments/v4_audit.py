"""Independent table checks without CUDA. Run 'collect' only in the experiment root."""
from pathlib import Path
from statistics import mean
import csv
import json
import hashlib
import os
import sys

REF=Path(__file__).resolve().parents[1]/"results"
SITES=("1_desk","1_desk2","1_xyz","1_room","cables_1","cables_2","plant_1",
       "plant_scene_1","sfm_garden","sfm_lab_room_2","bonn","vista","vista_new","vista_b3","meeting","office")
ETH=SITES[4:9]
KEYS="ok10_pct ok2_pct edge10_pct miss_pct close_pct mae_cm psnr ssim lpips".split()


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def hashfile(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def collect():
    src=Path(os.environ["SG_RUN"])
    out=src/"results"
    for group,n in [("diagnosis",25),("camera_fixed",4),("strong_fixed",5)]:
        book=src/"receipts"
        q=json.loads((book/(group+".json")).read_text())
        assert not q["failed"] and len(q["done"])==n
        for name,h in q["done"].items():
            f=book/(group+"_"+name+".json")
            assert hashfile(f)==h
            r=json.loads(f.read_text())
            assert r["exit"]==0
            assert all(hashfile(src/p)==v for p,v in r["outputs"].items())
    for kind in ("probe","camera","read","dense"):
        merge(out,kind)


def merge(out,kind):
    group=[q for f in sorted(out.glob(kind+"_*.csv")) for q in read(f)]
    with (out/(kind+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(group[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(group)


def diagnostics(d):
    synth=read(d/"synthetic.csv")
    assert len(synth)==576 and len({tuple(list(q.values())[:7])for q in synth})==576
    assert all(int(q["oracle"])==0 for q in synth)
    data=read(d/"probe.csv")
    assert len(data)==4*4+6*4+6*2+3 and all(int(q["thin"])>=int(q["center"])>=int(q["triple"]) for q in data)
    assert {q["scene"] for q in data}==set(SITES)|{"lap1","lap2","lap3"}
    cam=read(d/"camera.csv")
    assert len(cam)==24
    for r in cam:
        assert int(r["valid"])==sum(int(r[k])for k in ("ok","distant","close","miss"))
        assert abs(100*int(r["ok"])/int(r["valid"])-float(r["ok10_pct"]))<1e-9
    original=read(REF/"v3bi/scores.csv")
    new=read(d/"read.csv")
    dense=read(d/"dense.csv")
    assert len(new)==len(dense)==len(ETH)
    assert {r["scene"] for r in new}==set(ETH)
    for r in new:
        record,=[t for t in dense if t["scene"]==r["scene"]]
        ref,=[t for t in original if t["scene"]==r["scene"] and t["arm"]=="go" and t["mode"]=="sensor"]
        assert all(record[k]==r[k] for k in ("field","points"))
        assert all(record[k]==ref[k] for k in ("sensor","writes"))
        assert all(r[k]==ref[k] for k in ("views","valid"))
    print("conditions",len(synth),"input cohorts",len(data),"camera",len(cam))
    print("external",sum(int(r["views"]) for r in new),{k:mean(float(q[k]) for q in new) for k in KEYS})


def maps(d,tag):
    rows=read(d/(tag+".csv"))
    assert len({(q["scene"],q["arm"])for q in rows})==len(rows)
    for s in SITES:
        block={q["arm"]:q for q in rows if q["scene"]==s}
        if tag=="isolate":
            assert set(block)=={"base","color","move","edge","uniform","both"}
            assert all(len({block[a][k]for a in ("base","color","edge","uniform")})==1
                       for k in KEYS[:6])
        assert all(len({r[k]for r in block.values()})==1 for k in ("views","valid","queries","base","writes","size"))
        for r in block.values():
            assert int(r["size"])==72+16*int(r["points"])
            assert abs(sum(float(r[k])for k in ("ok10_pct","miss_pct","distant_pct","close_pct"))-100)<1e-8
    print(tag,len(rows),"maps",sum(int(r["views"])for r in rows),"views")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    if sys.argv[1:]==["collect"]:
        collect()
        diagnostics(Path(os.environ["SG_RUN"])/"results")
    else:
        diagnostics(REF/"v4")
        for tag in sys.argv[1:]:
            maps(REF/"v4",tag)
