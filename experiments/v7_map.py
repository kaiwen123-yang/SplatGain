"""Blind construction and sealed-field evaluation for new mapping experiments."""
import json
import os
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from experiments.v4_sources import TUM,ETH,SCAN,read,preload
from experiments.v4_queue import ROOT,sha,atomic,run
from experiments.v5_data import BANK,DEV,PRIVATE
from experiments.v5_recheck import reference
from experiments.v5_packets import inputs
from experiments import v4_controls as emit
from splatgain.v5_wire import encode,decode
from splatgain.v3x_compact import unpack

MODES=("direct","prior")
V6=Path(os.environ["SG_V6"])
DEVICES=tuple(DEV)


def setup():
    os.umask(0o077)
    torch.set_num_threads(1)
    preload()


def source(s,m):
    assert m in MODES
    c,z,k,T,g=inputs(BANK/s)
    file=reference(s,m)
    if m=="prior":
        T=np.fromfile(file.parent/"poses.f32","<f4").reshape(-1,4,4).astype("d")
        g=unpack(file.read_bytes())
    assert len(T)==len(z)
    return c,z,k,T,g


class Seal:
    def __init__(self,stage,s,m):
        self.d=ROOT/stage/m/"maps"/s
        self.d.mkdir(exist_ok=True,parents=True)
        self.scene=s
        self.start=sha(reference(s,m))
        self.records=[]

    def put(self,a,g,**values):
        if torch.is_tensor(g):
            g=g.detach().float().cpu().numpy()
        b=encode(g) if not isinstance(g,bytes) else g
        out=decode(b)
        assert np.isfinite(out).all() and np.all(out[:,7:10]>0)
        file=self.d/(a+".sgx")
        file.with_suffix(".part").write_bytes(b)
        file.with_suffix(".part").replace(file)
        self.records.append(dict(scene=self.scene,arm=a,initial=self.start,field=sha(file),
                                 points=len(out),size=len(b),**values))
        return out

    def finish(self,arms):
        items={r["arm"]:r for r in self.records}
        assert len(items)==len(arms)==len(self.records) and set(items)==set(arms)
        atomic(self.d/"sealed.json",[items[a]for a in arms])


def score(stage,s,m,arms):
    from experiments import v5_score as scoring
    out=ROOT/stage/m
    folder=out/"inputs"/s
    folder.mkdir(exist_ok=True,parents=True)
    seed=reference(s,m)
    p=folder/"seed.sg16"
    if not p.exists():
        p.symlink_to(seed)
    assert p.samefile(seed)
    atomic(folder/"seal.json",dict(files={p.name:sha(seed)}))
    (out/"results").mkdir(exist_ok=True)
    with patch.multiple(scoring,MAPS=out/"maps",BANK=out/"inputs",ARMS=tuple(arms),
                        ALL=("compact",*arms)),patch.object(emit,"ROOT",out):
        scoring.score(s)
    panel=read(out/"results"/("panel_"+s+".csv"))
    old=read(V6/"pair"/m/"results"/("panel_"+s+".csv"))[0]
    assert [q["arm"]for q in panel]==["compact",*arms]
    assert all(panel[0][k]==old[k]for k in ("sse","ok10","valid","miss","obj3_hit","obj7_hit","views","lost"))


def queue(stage,module,arms,*,scenes=DEVICES,modes=MODES,workers=6,prep=None,arguments=()):
    jobs={} if prep is None else dict(prep)
    prefix=set(jobs)
    for m in modes:
        for s in scenes:
            jobs[f"map_{m}_{s}"]=(prefix,module,[*arguments,"build",s,m],[f"{stage}/{m}/maps/{s}/sealed.json"])
    done=set(jobs)
    for m in modes:
        for s in scenes:
            jobs[f"score_{m}_{s}"]=(done,module,[*arguments,"score",s,m],[f"{stage}/{m}/results/panel_{s}.csv"])
    run(stage,jobs,workers)
    for m in modes:
        rows=[]; records=[]
        for s in scenes:
            d=ROOT/stage/m/"maps"/s
            items=json.loads((d/"sealed.json").read_text())
            assert [t["arm"]for t in items]==list(arms)
            for t in items:
                assert t["field"]==sha(d/(t["arm"]+".sgx"))
            if s not in PRIVATE:
                records+=items
            rows+=read(ROOT/stage/m/"results"/("panel_"+s+".csv"))
        emit.save(stage+"_"+m,rows)
        if records:
            emit.save(stage+"_"+m+"_maps",records)
