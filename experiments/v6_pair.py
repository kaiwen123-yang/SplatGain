"""Reapply identical profile evidence to three trained controls, on both starts."""
import os
import sys
import json
from unittest.mock import patch
import torch
from experiments.v4_queue import sha,ROOT,atomic,run
from experiments.v4_sources import read,preload
from experiments.v5_data import BANK,DEV,PRIVATE
from experiments.v5_delivery import predict
from experiments.v5_packets import inputs
from experiments import v4_controls as emit,v5_score as scoring,v5_fit as fit
from experiments.v6_main import setup
from experiments.v6_surface import FAMILIES,source,home
from splatgain.v5_wire import decode,encode
from splatgain.v6_section import sample,restrict
from splatgain.v6_budget import evidence,decide

DEST=ROOT/"pair"
KINDS=("aligned","pooled","outside","average")
ARMS=tuple(f"{a}_{j}"for j in fit.SEEDS for a in KINDS)+("analytic","nomove","noreveal","noinner")


@torch.inference_mode()
def build(s,m):
    preload()
    torch.cuda.set_per_process_memory_fraction(.15)
    b,g,z,K,T,origin=source(s,m)
    c=inputs(BANK/s)[0]
    extra,flanks=sample(c,z,K,T,confirm=2)
    d=DEST/m/"maps"/s
    d.mkdir(parents=True,exist_ok=True)
    n=len(g)
    src=evidence(g,z,K,T)
    rows=[]
    def store(a,h,t,extra_points,intermediate):
        path=d/(a+".sgx")
        path.write_bytes(encode(torch.cat([t,extra_points]).cpu().numpy()))
        rows.append(dict(scene=s,arm=a,model=h,source=sha(origin),field=sha(path),
                    points=len(t)+len(extra_points),profile=len(extra_points),
                    bytes=path.stat().st_size,initial=len(g),intermediate=intermediate))
    def edit(net,h,a,switch):
        f,*_=predict(b,net,switch)
        active=torch.cat([f[:n],f[n:][f[n:,10]*255>.5]],0).contiguous()
        dst=evidence(active,z,K,T)
        out=decide(g,active,src,dst,"safe")
        keep=torch.cat([out[:n],out[n:][out[n:,10]*255>.5]])
        # Apply the identical, separately quantized intermediate used by v6_agree.
        x=torch.tensor(decode(encode(keep.cpu().numpy())),device="cuda")
        pressure=evidence(x,flanks,K,T)
        store(a,h,restrict(x,pressure,1.3),extra,len(x))
    for j in fit.SEEDS:
        for k in KINDS:
            net,h=fit.restore(k,j)
            edit(net,h,f"{k}_{j}","on")
            if j==11 and k=="aligned":
                for name,switch in (("nomove","freeze"),("noreveal","retain"),("noinner","silent")):
                    edit(net,h,name,switch)
            del net
    store("analytic","none",restrict(g,evidence(g,flanks,K,T),1.3),extra,len(g))
    by={r["arm"]:r for r in rows}
    assert len(rows)==len(by)==len(ARMS)
    atomic(d/"sealed.json",[by[k]for k in ARMS])
    print(s,m,len(extra),by["aligned_11"]["points"])


def score(s,m):
    d=DEST/m
    (d/"results").mkdir(exist_ok=True)
    with patch.multiple(scoring,MAPS=d/"maps",BANK=home(m)/"inputs",ARMS=ARMS,
                        ALL=("compact",*ARMS)),patch.object(emit,"ROOT",d):
        scoring.score(s)
    old={t["arm"]:t for t in read(ROOT/"agree"/m/"results"/("panel_"+s+".csv"))}
    current={t["arm"]:t for t in read(d/"results"/("panel_"+s+".csv"))}
    for k,v in (("compact","compact"),("analytic","prioronly"),("aligned_11","twice")):
        diff=float(current[k]["ok10_pct"])-float(old[v]["ok10_pct"])
        print(k,diff)
        assert abs(diff)<.02


def queue():
    from experiments.v5_summary import verify_group
    verify_group(ROOT,"agree",76)
    jobs={f"make_{m}_{s}":(set(),"v6_pair",["build",s,m],[f"pair/{m}/maps/{s}/sealed.json"])
          for m in FAMILIES for s in DEV}
    deps=set(jobs)
    for m in FAMILIES:
        for s in DEV:
            jobs[f"score_{m}_{s}"]=(deps,"v6_pair",["score",s,m],[f"pair/{m}/results/panel_{s}.csv"])
    run("pair",jobs,6)
    for m in FAMILIES:
        rows=[]; meta=[]
        for s in DEV:
            d=DEST/m/"maps"/s
            items=json.loads((d/"sealed.json").read_text())
            assert all(sha(d/(r["arm"]+".sgx"))==r["field"]for r in items)
            if s not in PRIVATE:
                meta+=items
            rows+=read(DEST/m/"results"/("panel_"+s+".csv"))
        emit.save(m+"_pair",rows)
        emit.save(m+"_paired_fields",meta)


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    if sys.argv[1:]:
        with setup():
            {"build":build,"score":score}[sys.argv[1]](*sys.argv[2:])
    else:
        queue()
