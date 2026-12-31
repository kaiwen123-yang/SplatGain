"""Apply the same 3D visible-surface evaluation to the actual timed directional output and external map."""
import os
import sys
from unittest.mock import patch

import torch
from experiments.v4_queue import ROOT,run,sha
from experiments.v4_sources import read,TUM
from experiments.v4_controls import save
from experiments import v8_surface as evaluation
from experiments.v8_radiance import layers,draw

TASKS=tuple((s,str(j)) for s in TUM for j in range(8))
ORIGINAL=evaluation.frozen_output


def field(s,alias,j):
    from experiments.v3h_render import scene
    from experiments.v7_cycle import artifact
    arm="vector"if alias=="odds"else"go"
    rec,=[r for r in read(ROOT/"results/color_clock.csv")
           if r["rep"]==j and r["scene"]==s and r["arm"]==arm]
    parent=ROOT/"color_clock"/j/arm
    path=artifact(parent/s,"go")if arm=="go"else parent/f"{int(rec['position']):04d}"/"field.bin"
    assert sha(path)==rec["map_id"]and path.stat().st_size==int(rec["size"])
    q,=[v for v in read(ROOT/"results/color_clock_score.csv")
        if v["scene"]==s and v["arm"]==arm+"_"+j]
    return (scene(path) if arm=="go" else layers(path.read_bytes())),q


def optical(pair,ctx,fn):
    if len(pair)==6:
        return ORIGINAL(pair,ctx,fn)
    k,v,rgb,_,_,_,_,lost=ctx
    d,q=draw(pair,v,k[0],*rgb.shape[1:3],lost)
    values,_,stats=ORIGINAL(tuple(g for g,code in pair),ctx,fn)
    assert torch.equal(d,values[...,0].double())
    return values,(255.*q).clamp(0.,255.).byte(),stats


def audit(s,j):
    assert (s,j)in TASKS
    with patch.multiple(evaluation,field=field,frozen_output=optical):
        data=evaluation.audit(s,j,publish=False)
    for r in data:
        assert r["arm"]in ("go","odds")
        if r["arm"]=="odds":
            r["arm"]="vector"
    save("color_surface_"+s+"_"+j,data)


def queue():
    assert (ROOT/"receipts/color_clock.exit").read_text().strip()=="0"
    jobs={s+"_"+j:(set(),"v8_color_surface",[s,j],[f"results/color_surface_{s}_{j}.csv"])for s,j in TASKS}
    run("color_surface",jobs,4)
    save("color_surface",[r for s,j in TASKS for r in read(ROOT/f"results/color_surface_{s}_{j}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    audit(*sys.argv[1:])if sys.argv[1:]else queue()
