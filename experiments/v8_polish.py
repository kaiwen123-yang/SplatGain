"""Can the effect of a learned edit survive equal additional work on the actual writing views?"""
import os
import sys
import json
from unittest.mock import patch

from experiments.v4_queue import ROOT, run, sha
from experiments.v4_sources import read
from experiments.v4_controls import save
from experiments.v8_store import FOLDS, reopen, init
from experiments import v8_horizon as original
from experiments.v8_horizon import ACTIONS
from experiments.v8_refit_fields import DEST as FROZEN


ROOTS = ("joint_11","pool_11","plain_11","outer_11")
DEST = ROOT/"polish"
CAMERAS = ("x1","previous")


def obtain(s, arm):
    assert s in ("lap1","lap2","lap3") and arm in ROOTS
    src = FROZEN/s
    rec, = [t for t in json.loads((src/"sealed.json").read_text()) if t["arm"]==arm]
    f = src/(arm+".bin")
    receipt = json.loads((ROOT/"receipts"/f"rendered_build_{s}.json").read_text())
    assert sha(f)==rec["field"]==receipt["outputs"][str(f.relative_to(ROOT))]
    return f.read_bytes()


def build(n, arm):
    raw = obtain("lap"+n,arm)
    home = DEST/arm/n
    home.mkdir(parents=True,exist_ok=False)
    assert len(raw) == len(original.baseline(n))
    def output(name,rows):
        assert name == f"horizon_small_pose_{n}"
        save(f"polish_{arm}_small_pose_{n}",rows)
    # Keep the previously sealed algorithm byte-identical. Only the input and output names change.
    with patch.multiple(original,baseline=lambda _:raw, save=output):
        original.train(n,"small_pose",out=home)


def grade(n, arm, camera):
    init()
    from experiments.v8_grade import evaluate
    data = dict(reopen(DEST/arm/n,ACTIONS))
    data["start"] = obtain("lap"+n,arm)
    strat, records = evaluate(n,data,camera,[(a,"mix_rgb")for a in data])
    if camera=="x1":
        start, = [v for v in records if v["arm"] == "start_mix_rgb"]
        expected, = [t for t in read(ROOT/"results/rendered_panel.csv")
                     if t["scene"]=="lap"+n and t["arm"]==arm]
        for k in ("ok10","ok2","miss","close","distant","valid","sse"):
            assert int(expected[k])==int(start[k])
    for tag, rows in (("bands",strat), ("quality",records)):
        save(f"polish_{tag}_{arm}_{n}_{camera}",[dict(initial=arm,**v)for v in rows])


def queue():
    jobs = {}
    for a in ROOTS:
        for n in FOLDS:
            files = [f"polish/{a}/{n}/{k}.bin"for k in ACTIONS]
            jobs["write_"+a+"_"+n]=(set(),"v8_polish",["write",n,a],
                 files+[f"polish/{a}/{n}/sealed.json",f"results/polish_{a}_small_pose_{n}.csv"])
    before = set(jobs)
    for a in ROOTS:
        for n in FOLDS:
            for cam in CAMERAS:
                key=f"{a}_{n}_{cam}"
                jobs["read_"+key]=(before,"v8_polish",["read",n,a,cam],
                                  [f"results/polish_{k}_{key}.csv"for k in ("bands","quality")])
    run("polish",jobs,6)
    save("polish_cost",[dict(initial=a, **v)for a in ROOTS for n in FOLDS
                        for v in read(ROOT/f"results/polish_{a}_small_pose_{n}.csv")])
    for k in ("bands","quality"):
        save("polish_"+k,[v for a in ROOTS for n in FOLDS for cam in CAMERAS
                          for v in read(ROOT/f"results/polish_{k}_{a}_{n}_{cam}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if not sys.argv[1:]:
        queue()
    else:
        {"write":build,"read":grade}[sys.argv[1]](*sys.argv[2:])
