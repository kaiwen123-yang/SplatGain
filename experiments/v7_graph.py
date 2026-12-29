"""Matched physical-address graph fits with and without relative precision calibration."""
from contextlib import contextmanager
from functools import partial
import os
import sys
from unittest.mock import patch
import torch
from experiments import v7_train as fit,v7_causes as diag,v7_choice as previous,v7_neighbors as bank
from experiments.v7_map import ROOT,run,setup,read,emit
from experiments.v7_material import SIZE,EXTRA,objective
from experiments.v5_summary import verify_group
from splatgain.v7_graph import GraphUpdate
from splatgain.v7_responsibility import KINDS

MODES={"graph":"native","scaled":"conservative","relative":"balanced"}


@contextmanager
def adapter(tag):
    dest=ROOT/tag
    for key in ("receipts","results"):
        (dest/key).mkdir(exist_ok=True,parents=True)
    with patch.multiple(fit,ROOT=dest,MODELS=dest/"trained",PARAMETERS=SIZE,STEPS=previous.STEPS,
                        Responsibility=partial(GraphUpdate,mode=MODES[tag]),objective=objective,
                        schedule=previous.schedule,load=bank.load), \
         patch.multiple(diag,load=bank.load,CONTROLS=diag.CONTROLS+EXTRA),patch.object(emit,"ROOT",dest):
        yield


def restore(tag,k,j):
    with patch.multiple(fit,MODELS=ROOT/tag/"trained",STEPS=previous.STEPS,
                        Responsibility=partial(GraphUpdate,mode=MODES[tag])):
        return fit.restore(k,j)


def queue(tag):
    verify_group(ROOT,"neighbors",6)
    jobs={"pilot":(set(),"v7_graph",[tag,"pilot"],[tag+"/receipts/start_cause.json"])}
    for j in fit.SEEDS:
        for k in KINDS:
            path=f"{tag}/trained/{k}_{j}/"
            jobs[f"{k}_{j}"]=({"pilot"},"v7_graph",[tag,"train",k,str(j)],[path+f for f in ("receipt.json","net.pt","curve.csv")])
    jobs["confirm"]=(set(jobs),"v7_graph",[tag,"confirm"],[tag+"/results/training.csv"])
    for i in range(6):
        jobs[f"eval_{i}"]=({"confirm"},"v7_graph",[tag,"assess",str(i)],[f"{tag}/results/cause_{i}.csv"])
    run(tag,jobs,6)
    dest=ROOT/tag/"results"
    emit.save(tag+"_training",read(dest/"training.csv"))
    rows=[r for i in range(6)for r in read(dest/f"cause_{i}.csv")]
    assert len(rows)==len(diag.PUBLIC)*len(diag.EVAL)*(len(diag.ARMS)+len(EXTRA))
    emit.save(tag+"_causes",rows)


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    tag=sys.argv[1]
    assert tag in MODES
    if len(sys.argv)==2:
        queue(tag)
    else:
        with adapter(tag):
            task=sys.argv[2]
            if task=="pilot":
                setup()
                fit.pilot()
            elif task=="train":
                setup()
                torch.cuda.set_per_process_memory_fraction(.14)
                fit.train(sys.argv[3],int(sys.argv[4]))
            elif task=="confirm":
                fit.confirm()
            else:
                diag.assess(int(sys.argv[3]))
