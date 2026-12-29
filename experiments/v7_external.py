"""Fresh independent GOFusion control, pinned retained-keyframe config. No query reads."""
import json
import os
import sys
import re
import subprocess
from unittest.mock import patch
import numpy as np
from experiments.v7_sources import HERE,NAMES,source
from experiments.v4_queue import ROOT,run,sha,atomic
from experiments.v4_sources import read
from experiments.v4_controls import save
from experiments.v3af_clock import EXTERNAL,CONFIG,PARAMS,clock
from experiments.v3ad_baseline import files
from experiments.eth_external import configure
from experiments.eth_audit import compare

OUT=HERE/"comparison"


def artifact(s):
    d=OUT/"runs"/s
    rec=json.loads((d/"receipt.json").read_text())
    if not rec["valid"]:
        return None
    p=d/"goRun"/"gs"/"merged"/("iteration_"+str(rec["writes"]))/"point_cloud.ply"
    assert sha(p)==rec["field"]
    return p


def build(s):
    home=HERE/"inputs"/s
    meta=json.loads((home/"seal.json").read_text())
    _,_,k,T,_=source(s)
    d=OUT/"external"/s
    src=d/"mav0"
    raw=home/"tracker/mav0"
    src.mkdir(exist_ok=True,parents=True)
    for key in ("rgb0","depth0","cam0","cam1","gt_trajectory.csv"):
        p=src/key
        actual=raw/("rgb0" if key.startswith("cam")else key)
        if not p.exists():
            p.symlink_to(actual,target_is_directory=actual.is_dir())
        assert p.samefile(actual)
    schedule,identity=files(src)
    assert identity==meta["sensor"] and len(schedule)==len(T)==meta["writes"]
    assert sha(src/"gt_trajectory.csv")==meta["camera"]
    config=d/"config"
    config.mkdir(exist_ok=True)
    K=np.array([[k[0]/4,0,(k[2]-1)/4],[0,k[1]/4,(k[3]-1)/4],[0,0,1.]])
    for name in (CONFIG,"okvis2.yaml","se2.yaml"):
        original=EXTERNAL/"external/1_desk/config"/name
        (config/name).write_text(configure(original.read_text(),K,name))
    assert sha(config/CONFIG)==PARAMS
    job=OUT/"runs"/s
    job.mkdir(parents=True,exist_ok=True)
    with patch.object(clock,"SMOOTH",OUT):
        log=job/"stdout.log"
        if not log.exists():
            cmd,cwd,env=clock.command(s,"go",job)
            with log.open("xb")as f:
                proc=subprocess.run(cmd,cwd=cwd,env=env,stdout=f,stderr=f)
            (job/"exit").write_text(str(proc.returncode))
    text=log.read_text(errors="replace")
    status=int((job/"exit").read_text())
    pairs=[(int(i),int(j)) for i,j in re.findall(r"SG8 RETURN (\d+) (\d+)",text)]
    times=[int(r["#timestamp [ns]"])for r in read(src/"rgb0/data.csv")]
    same=pairs==[(u,u)for u in times]
    ok=status==0 and same and "SG8 DROP"not in text and "GS integration failed"not in text
    ok=ok and "20/20"in text and "Processing complete."in text
    row=dict(scene=s,writes=len(T),valid=int(ok),status=status,paired=len(pairs),exact=int(same),
             params=PARAMS,mapper=clock.BINARY,sensor=identity,camera=meta["camera"],field="",keyframes=0,
             log=sha(log),max_m="",max_rad="",points=0)
    if ok:
        dest=job/"goRun"
        delta=compare(src/"gt_trajectory.csv",dest/"gt_trajectory.csv-gs.csv")
        summary,=read(next(dest.glob("*run_summary.csv")))
        assert delta["rows"]==len(T) and max(delta["max_m"],delta["max_rad"])<1.e-6
        assert int(summary["keyframes"])==len(T)
        f=dest/"gs"/"merged"/("iteration_"+str(len(T)))/"point_cloud.ply"
        row.update(field=sha(f),keyframes=len(T),max_m=delta["max_m"],max_rad=delta["max_rad"],
                   points=int(summary["final_global_gaussian_count"]))
    atomic(job/"receipt.json",row)
    print(s,ok,len(pairs),status)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        build(sys.argv[1])
    else:
        run("transfergo",{s:(set(),"v7_external",[s],[f"fresh/comparison/runs/{s}/receipt.json"])for s in NAMES},3)
        save("fresh_external",[json.loads((OUT/"runs"/s/"receipt.json").read_text())for s in NAMES])
