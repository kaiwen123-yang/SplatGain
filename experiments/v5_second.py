"""Second, matched training and support test. Keep the first cohort immutable."""
import sys
import os
import json
from unittest.mock import patch
from contextlib import ExitStack,contextmanager
import torch
from experiments.v4_queue import run,sha,ROOT
from experiments.v5_data import DEV
from experiments import v5_fit as fit,v5_delivery as delivery,v5_score as evaluation
from splatgain.v5_compete import WitnessUpdate

OLD=fit.packet
HOME=ROOT/"competitive"
START=delivery.store_field


def attach(s,train=False):
    b=OLD(s,train)
    p=ROOT/"witness"/s
    r=json.loads((p/"seal.json").read_text())
    assert r["source"]==sha(fit.DEST/s/"seal.json") and r["data"]==sha(p/"data.pt")
    b["witness"]=torch.load(p/"data.pt",weights_only=True,map_location="cuda")
    return b


def compact(d,a,g,x,head,weight,b):
    # Exactly zero after 8-bit quantization, no visibility mass removed.
    n=len(b["field"])
    kept=g[n:,10]*255>.5
    packed=torch.cat([g[:n],g[n:][kept]],0)
    return START(d,a,packed,x,head,weight,b)


@contextmanager
def setup():
    import experiments.v4_controls as controls
    home=HOME/"maps"
    with ExitStack() as stack:
        stack.enter_context(patch.multiple(fit,LayerUpdate=WitnessUpdate,FITS=HOME/"trained",packet=attach,ROOT=HOME))
        stack.enter_context(patch.multiple(delivery,MAPS=home,FITS=HOME/"trained",packet=attach,store_field=compact))
        stack.enter_context(patch.multiple(evaluation,MAPS=home))
        stack.enter_context(patch.multiple(controls,ROOT=HOME))
        yield


def queue():
    assert not json.loads((ROOT/"receipts/witness.json").read_text())["failed"]
    for n in ("results","receipts"):
        (HOME/n).mkdir(parents=True,exist_ok=True)
    jobs={"a":(set(),"v5_second",["pilot"],["competitive/receipts/pilot.json"])}
    for i in fit.SEEDS:
        for k in fit.KINDS:
            prefix=f"competitive/trained/{k}_{i}/"
            jobs[f"{i}_{k}"]=({"a"},"v5_second",["fit",k,str(i)],[prefix+"receipt.json",prefix+"net.pt"])
    jobs["summary"]=(set(jobs),"v5_second",["summary"],["competitive/results/training.csv"])
    for s in DEV:
        jobs["map_"+s]=({"summary"},"v5_second",["map",s],[f"competitive/maps/{s}/sealed.json"])
    sealed=set(jobs)
    for s in DEV:
        jobs["read_"+s]=(sealed,"v5_second",["read",s],[f"competitive/results/panel_{s}.csv"])
    run("second",jobs,5)


if __name__=="__main__":
    torch.set_num_threads(1)
    os.umask(0o077)
    if len(sys.argv)==1:
        queue()
    else:
        op=sys.argv[1]
        with setup():
            if op in ("pilot","fit"):
                fit.preload()
                torch.cuda.set_per_process_memory_fraction(.16)
                if op=="pilot":
                    fit.pilot()
                else:
                    fit.train(sys.argv[2],int(sys.argv[3]))
            elif op=="map":
                delivery.build(sys.argv[2])
            elif op=="summary":
                delivery.training()
            elif op=="read":
                evaluation.score(sys.argv[2])
            else:
                raise ValueError(op)
