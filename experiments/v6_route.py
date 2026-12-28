"""Second matched training run. Keep the first fit and its receipts immutable."""
import sys
import os
import json
import torch
from contextlib import contextmanager
from unittest.mock import patch
from experiments import v5_fit as fit,v5_score as scoring,v4_controls as emit,v6_main as main
from experiments.v4_queue import ROOT,sha,run,atomic
from experiments.v4_sources import read,preload
from experiments.v5_data import DEV,PRIVATE
from experiments.v5_delivery import predict
from experiments.v5_second import compact
from experiments.v6_credit import credited
from splatgain.v6_route import RouteUpdate,VARIANTS
from splatgain.v6_relation import RelationUpdate,write

DEST=ROOT/"route"
EXTRA=("double","unprotected","uniform","freeze","retain","silent","anchored","corrected")
ARMS=tuple(f"{k}_{j}"for j in fit.SEEDS for k in VARIANTS)+EXTRA
teacher=fit.teacher


@contextmanager
def setup():
    for p in ("receipts","results"):
        (DEST/p).mkdir(exist_ok=True,parents=True)
    with patch.multiple(fit,LayerUpdate=RouteUpdate,KINDS=VARIANTS,ROOT=DEST,
                        packet=credited,FITS=DEST/"model",teacher=lambda *x:teacher(*x,joint_profile=True)), \
         patch.multiple(main,RelationUpdate=RouteUpdate,KINDS=VARIANTS),patch.object(emit,"ROOT",DEST):
        yield


@torch.inference_mode()
def build(s):
    b=credited(s)
    d=DEST/"maps"/s
    d.mkdir(exist_ok=True,parents=True)
    items=[]
    def field(a,net,h,switch="on"):
        f,x,_,head=predict(b,net,switch)
        assert f.isfinite().all() and not x[0].any()
        q=compact(d,a,f,x,head,h,b)
        items.append(dict(scene=s,writes=len(x),**q))
    for j in fit.SEEDS:
        for k in VARIANTS:
            net,h=fit.restore(k,j)
            field(f"{k}_{j}",net,h)
            if k=="route" and j==11:
                for v in EXTRA[:-2]:
                    net.double_damping=v=="double"
                    net.unprotected=v=="unprotected"
                    field(v,net,h,"on" if v in ("double","unprotected") else v)
            del net
    with patch.multiple(fit,FITS=ROOT/"model",LayerUpdate=RelationUpdate):
        net,h=fit.restore("aligned",11)
        field("anchored",net,h)
        net.finish=lambda b,r,x,u,a,m:write(b,r,x,u,a,m)
        field("corrected",net,h)
    index={r["arm"]:r for r in items}
    assert len(index)==len(items)==len(ARMS)
    assert index["retain"]["modified"]==index["freeze"]["translation_mm"]==0
    assert index["anchored"]["field"]!=index["corrected"]["field"]
    atomic(d/"sealed.json",[index[k]for k in ARMS])


def score(s):
    with patch.multiple(scoring,MAPS=DEST/"maps",ARMS=ARMS,ALL=("compact",*ARMS)):
        scoring.score(s)
    rows=read(DEST/"results"/("panel_"+s+".csv"))
    a,=[r for r in read(ROOT/"results"/("panel_"+s+".csv")) if r["arm"]=="aligned_11"]
    assert abs(float(rows[-2]["ok10_pct"])-float(a["ok10_pct"]))<.02


def queue():
    from experiments.v5_summary import verify_group
    verify_group(ROOT,"credits",6)
    jobs={"pilot":(set(),"v6_route",["pilot"],["route/receipts/pilot.json"])}
    for j in fit.SEEDS:
        for k in VARIANTS:
            d=f"route/model/{k}_{j}/"
            jobs[f"{j}_{k}"]=({"pilot"},"v6_route",["fit",k,str(j)],[d+"receipt.json",d+"net.pt"])
    jobs["summary"]=(set(jobs),"v6_route",["summary"],["route/results/training.csv"])
    for s in DEV:
        jobs["build_"+s]=({"summary"},"v6_route",["build",s],[f"route/maps/{s}/sealed.json"])
    deps=set(jobs)
    for s in DEV:
        jobs["score_"+s]=(deps,"v6_route",["score",s],[f"route/results/panel_{s}.csv"])
    run("route",jobs,5)
    rows=[]; meta=[]
    for s in DEV:
        d=DEST/"maps"/s
        items=json.loads((d/"sealed.json").read_text())
        assert all(sha(d/(r["arm"]+".sgx"))==r["field"] for r in items)
        if s not in PRIVATE:
            meta+=items
        rows+=read(DEST/"results"/("panel_"+s+".csv"))
    for name,records in (("route_scores",rows),("route_fields",meta),("route_training",read(DEST/"results/training.csv"))):
        emit.save(name,records)


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    if sys.argv[1:]:
        with setup():
            mode=sys.argv[1]
            if mode in ("pilot","fit","build"):
                torch.cuda.set_per_process_memory_fraction(.16)
                preload()
            if mode=="pilot":
                fit.pilot()
            elif mode=="fit":
                fit.train(sys.argv[2],int(sys.argv[3]))
            elif mode=="summary":
                main.verify()
            else:
                {"build":build,"score":score}[mode](sys.argv[2])
    else:
        queue()
