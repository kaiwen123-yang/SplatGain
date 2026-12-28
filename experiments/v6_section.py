"""Corroborate a local profile in the write set. No scoring inputs in construction."""
import json
import os
import sys
import torch
import numpy as np
from unittest.mock import patch
from experiments.v5_data import DEV,PRIVATE,BANK,ROOT,sha,run,atomic
from experiments.v4_sources import read,preload
from experiments.v5_packets import inputs
from experiments.v5_recheck import reference
from experiments.v6_surface import FAMILIES,home
from experiments import v4_controls as emit,v5_score as scoring
from splatgain.v6_section import sample,restrict
from splatgain.v6_budget import evidence
from splatgain.v5_wire import decode,encode

ARMS=("safe","fill","flank","combined","mild","strong","isotropic","offset","analytic")
DEST=ROOT/"section"


@torch.inference_mode()
def build(s,mode):
    preload()
    torch.cuda.set_per_process_memory_fraction(.15)
    data=home(mode)/"maps"/s
    record,=[r for r in json.loads((data/"sealed.json").read_text())if r["arm"]=="safe"]
    p=data/"safe.sgx"
    origin=reference(s,mode)
    assert sha(p)==record["field"] and sha(origin)==record["source"]
    field=torch.tensor(decode(p.read_bytes()),device="cuda")
    c,z,K,T,g=inputs(BANK/s)
    if mode=="prior":
        T=np.fromfile(origin.parent/"poses.f32","<f4").reshape(-1,4,4).astype("d")
    extra,d=sample(c,z,K,T)
    mass=evidence(field,d,K,T)
    away=d.copy()
    away[:,:,11:]=d[:,:,:-11]
    away[:,:,:11]=0
    displaced=evidence(field,away,K,T)
    out=DEST/mode/"maps"/s
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    def put(name,g,add=False):
        f=out/(name+".sgx")
        if add:
            g=torch.cat([g,extra])
        f.write_bytes(p.read_bytes() if name=="safe" else encode(g.cpu().numpy()))
        rows.append(dict(scene=s,arm=name,source=sha(origin),previous=record["field"],field=sha(f),
                         points=len(g),extra=len(extra) if add else 0,bytes=f.stat().st_size,
                         flanks=int(np.count_nonzero(d)),conflicts=int((mass[:,2]>.5).sum())))
    put("safe",field)
    put("fill",field,True)
    main=restrict(field,mass,1.3)
    put("flank",main)
    put("combined",main,True)
    put("mild",restrict(field,mass,.55),True)
    put("strong",restrict(field,mass,2.6),True)
    put("isotropic",restrict(field,mass,1.3,False),True)
    put("offset",restrict(field,displaced,1.3),True)
    from splatgain.v3x_compact import unpack
    raw=torch.tensor(unpack(origin.read_bytes()),device="cuda")
    put("analytic",restrict(raw,evidence(raw,d,K,T),1.3),True)
    assert [q["arm"]for q in rows]==list(ARMS)
    atomic(out/"sealed.json",rows)
    print(s,mode,len(extra),rows[0]["conflicts"])


def score(s,mode):
    d=DEST/mode
    (d/"results").mkdir(exist_ok=True)
    with patch.multiple(scoring,MAPS=d/"maps",BANK=home(mode)/"inputs",ARMS=ARMS,
                        ALL=("compact",*ARMS)),patch.object(emit,"ROOT",d):
        scoring.score(s)
    rows=read(d/"results"/("panel_"+s+".csv"))
    previous={q["arm"]:q for q in read(home(mode)/"results"/("panel_"+s+".csv"))}
    for q in rows[:2]:
        assert all(q[k]==previous[q["arm"]][k]for k in ("sse","valid","miss","ok10","obj3_hit","obj7_hit"))


def queue():
    from experiments.v5_summary import verify_group
    verify_group(ROOT,"surface",76)
    jobs={f"make_{m}_{s}":(set(),"v6_section",["build",s,m],[f"section/{m}/maps/{s}/sealed.json"])
          for m in FAMILIES for s in DEV}
    deps=set(jobs)
    for m in FAMILIES:
        for s in DEV:
            jobs[f"score_{m}_{s}"]=(deps,"v6_section",["score",s,m],[f"section/{m}/results/panel_{s}.csv"])
    run("section",jobs,6)
    for m in FAMILIES:
        rows=[]; meta=[]
        for s in DEV:
            d=DEST/m/"maps"/s
            items=json.loads((d/"sealed.json").read_text())
            assert all(sha(d/(r["arm"]+".sgx"))==r["field"]for r in items)
            if s not in PRIVATE:
                meta+=items
            rows+=read(DEST/m/"results"/("panel_"+s+".csv"))
        emit.save(m+"_section",rows)
        emit.save(m+"_edits",meta)


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    if sys.argv[1:]:
        {"build":build,"score":score}[sys.argv[1]](*sys.argv[2:])
    else:
        queue()
