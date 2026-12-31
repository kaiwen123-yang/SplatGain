"""Re-evaluate the exact eight prefetch clock rounds in visible 3D space."""
import os
import sys
from unittest.mock import patch

import torch
from experiments.v4_queue import ROOT,run,sha
from experiments.v4_sources import read
from experiments.v4_controls import save
from experiments.v8_color_surface import TASKS
from experiments import v8_surface as evaluation
from experiments.v9_render import load,project,MODES
from splatgain.v8_unranged import angular


def field(s,alias,j):
    from experiments.v7_cycle import artifact
    name="ahead"if alias=="odds"else"go"
    rec,=[r for r in read(ROOT/"results/prefetch_clock.csv")if r["scene"]==s and r["arm"]==name and r["rep"]==j]
    parent=ROOT/"prefetch_clock"/j/name
    file=artifact(parent/s,"go")if name=="go"else parent/f"{int(rec['position']):04d}"/"field.bin"
    assert sha(file)==rec["map_id"]and file.stat().st_size==int(rec["size"])
    ref,=[r for r in read(ROOT/"results/prefetch_clock_score.csv")if r["scene"]==s and r["arm"]==name+"_"+j]
    model=load({},file)if name=="go"else load({name:file.read_bytes()})
    return model[name],ref


def optical(model,ctx,fn):
    K,V=ctx[:2]
    ids=angular(K[0],torch.linalg.inv(V)[:,:3,:3],480,640)
    z,pic=project(model,ctx,fn,ids)
    return z,pic,None


def audit(s,j,publish=True):
    assert (s,j)in TASKS and evaluation.METHODS==MODES
    with patch.multiple(evaluation,field=field,frozen_output=optical,READS=MODES):
        records=evaluation.audit(s,j,publish=False)
    for v in records:
        if v["arm"]=="odds":
            v["arm"]="ahead"
    assert len(records)==8
    if publish:
        save("v9_surface_"+s+"_"+j,records)
    return records


def queue():
    assert (ROOT/"receipts/prefetch_clock.exit").read_text().strip()=="0"
    jobs={s+"_"+j:(set(),"v9_surface",[s,j],[f"results/v9_surface_{s}_{j}.csv"])for s,j in TASKS}
    run("v9_surface",jobs,2)
    save("v9_surface",[v for s,j in TASKS for v in read(ROOT/f"results/v9_surface_{s}_{j}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    audit(*sys.argv[1:])if sys.argv[1:]else queue()
