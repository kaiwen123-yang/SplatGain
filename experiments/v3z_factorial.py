"""Six paired causes, eight factorial actions and five controls on real Gaussian maps."""
from statistics import mean
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
import cv2
import sys
from experiments.v3z_protocol import (PUB,OUT,DEV,TRAIN,CASES,ACTIONS,CONTROLS,WINDOWS,KEYS,load,
            times, actual, entry, policy, assess, read,publish,digest,BUDGET)

ARMS = ACTIONS+CONTROLS
MODES = ("follow","fixed")
NAMES = KEYS+("restored","damaged")


def summarize(rows):
    def total(k):
        return sum(float(x[k]) for x in rows)
    valid = total("valid")
    hit = total("hit")
    edge = total("edge")
    return dict(events=len(rows),valid=int(valid),ok10_pct=100*total("ok10")/valid,
            ok2_pct=100*total("ok2")/valid,ok5_pct=100*total("ok5")/valid,
            miss_pct=100*(1.-hit/valid),edge10_pct=100*total("edge_ok")/edge if edge else 0.,
            mae_cm=100*total("abs_m")/hit if hit else 0.,capped_cm=100*total("cap_m")/valid,
            near_pct=100*total("near")/valid,far_pct=100*total("far")/valid,
            recovery_pp=100*total("restored")/valid,damage_pp=100*total("damaged")/valid,
            psnr=-10.*np.log10(max(total("sse")/total("channels"),1.e-14)),
            **{k:total(k)/len(rows) for k in ("trans_cm","rot_deg","old_tiles","new_tiles","moved","added")})


@torch.inference_mode()
def run(s,smoke=False):
    assert s in (TRAIN if smoke else DEV)
    d = OUT/"factorial"/s
    data,info = load("original" if smoke else "smooth",s)
    d.mkdir(parents=True,exist_ok=True)
    if not smoke and (d/"receipt.csv").exists():
        seal, = read(d/"receipt.csv")
        assert seal["track"]==info["track"] and seal["scores"]==digest(d/"records.csv")
        return
    details = []
    for j,t in enumerate(times(data)[:1 if smoke else WINDOWS]):
        source,T,receipt = actual(data,s,t)
        for case in CASES:
            state,P = entry(data,t,source,T,case)
            baseline = {}
            for arm in ARMS:
                camera,a = policy(state,P,arm)
                result = assess(data,t,state,P,camera,a)
                for view in MODES:
                    row,ok = result[view]
                    if arm=="frozen":
                        baseline[view] = ok
                    base = baseline[view]
                    fix,harm = int((ok&~base).sum()),int((base&~ok).sum())
                    assert int(base.sum())+fix-harm==row["ok10"]
                    assert row["valid"]==row["ok10"]+row["near"]+row["far"]+row["valid"]-row["hit"]
                    assert all(np.isfinite(float(x)) for x in row.values())
                    if not arm.endswith("append"):
                        assert row["old_tiles"]<=BUDGET and row["new_tiles"]<=BUDGET
                        assert row["added"]<=25*BUDGET
                    details.append(dict(scene=s,event=t,case=case,arm=arm,view=view,**receipt,**row,
                                        restored=fix,damaged=harm))
                if smoke and arm in ("frozen","camera","joint","append"):
                    print(case,arm,*[round(float(row[k]),4) for k in ("trans_cm","rot_deg","added")],fix,harm,flush=True)
        if j%3==0:
            print(s,j,t,len(details),receipt["patch"],flush=True)
    if smoke:
        print("smoke",len(details),flush=True)
        return
    assert len(details)==WINDOWS*len(CASES)*len(ARMS)*2
    publish(d,"records",details)
    publish(d,"receipt",[dict(**info,rows=len(details),scores=digest(d/"records.csv"))])


def collect():
    all_rows,receipts = [],[]
    for s in DEV:
        d = OUT/"factorial"/s
        log, = read(d/"receipt.csv")
        assert log["scores"]==digest(d/"records.csv") and log["scene"]==s
        rows = read(d/"records.csv")
        assert len(rows)==int(log["rows"])==WINDOWS*len(CASES)*len(ARMS)*2
        receipts.append(log)
        all_rows += rows
    groups = defaultdict(list)
    for x in all_rows:
        groups[x["scene"],x["event"],x["case"],x["view"]].append(x)
    upper,selections,contrasts = [],[],[]
    for (s,t,case,view),items in groups.items():
        assert len({r["field"] for r in items})==len({r["valid"] for r in items})==1
        g = {r["arm"]:r for r in items}
        assert set(g)==set(ARMS)
        def ok(name):
            return float(g[name]["ok10"])
        best = max(ACTIONS,key=ok)
        upper.append(dict(g[best],arm="oracle8"))
        selections.append(dict(scene=s,event=t,case=case,view=view,winner=best,
                       hindsight_correct=int(ok(best)),observed_correct=int(ok("joint")),
                       regret=int(ok(best)-ok("joint"))))
        contrast = dict(scene=s,event=t,case=case,view=view,valid=int(float(g[best]["valid"])))
        for group,arms in (("camera",("camera","camera_old","camera_new","joint")),
                           ("old",("old","camera_old","old_new","joint")),
                           ("new",("new","camera_new","old_new","joint"))):
            contrast[group] = sum(ok(a)*(1. if a in arms else -1.) for a in ACTIONS)/4.
        contrast["camera_new_interaction"] = .5*((ok("camera_new")-ok("new"))-(ok("camera")-ok("frozen"))+
                          (ok("joint")-ok("old_new"))-(ok("camera_old")-ok("old")))
        contrasts.append(contrast)
    index = defaultdict(list)
    for q in all_rows+upper:
        index[q["scene"],q["case"],q["view"],q["arm"]].append(q)
    table = []
    for (scene,case,view,arm),items in index.items():
        assert len(items)==WINDOWS
        table.append(dict(scene=scene,case=case,view=view,arm=arm,**summarize(items)))
    output = []
    for case in CASES:
        for view in MODES:
            for arm in (*ARMS,"oracle8"):
                rows = [r for r in table if (r["case"],r["view"],r["arm"])==(case,view,arm)]
                assert len(rows)==4
                keys = [k for k in rows[0] if k not in ("scene","case","view","arm","events","valid")]
                output.append(dict(case=case,view=view,arm=arm,events=4*WINDOWS,
                                   **{k:mean(r[k] for r in rows) for k in keys}))
    PUB.mkdir(parents=True,exist_ok=True)
    for k,r in (("factorial",output),("factorial_scene",table),("factorial_receipts",receipts),
                ("factorial_ceiling",selections),("factorial_effects",contrasts)):
        publish(PUB,k,r)
    print(len(all_rows),len(table),len(output),len(upper),flush=True)


if __name__=="__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.055)
    if sys.argv[1]=="collect":
        collect()
    elif sys.argv[1]=="smoke":
        run(TRAIN[0],True)
    else:
        run(sys.argv[1])
