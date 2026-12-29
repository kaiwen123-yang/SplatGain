"""Test whether an independent rendering derivative lets stereo candidates keep narrow apertures."""
import os
import sys
import json
import torch
from experiments import v7_inner as inside
from experiments.v7_owner import VALID
from experiments.v7_stereo import predictions
from experiments.v7_map import setup,ROOT,run,sha,emit,read
from experiments.v5_summary import verify_group
from splatgain.v5_wire import decode
from splatgain.v7_shelter import inspect,masks,splats
from splatgain.v7_birth import fit

GROUP="admission"
DEST=inside.HERE/GROUP
BASE=("protected","joint_main")
CONFIG=dict(radiance=dict(geometry=0.,guard=0.,trust=0.),depth=dict(guard=0.),
             joint={},soft=dict(guard=.01,geometry=.08),firm=dict(guard=.15,trust=.40),
             selfcheck={},warm={},texture={},demand={},uniform={},sparse={})
STEPS=(1,4,12)
ARMS=BASE+tuple(f"{a}_{k}_{n}"for a in BASE for k in CONFIG for n in STEPS)


@torch.inference_mode()
def build(s):
    assert s in VALID
    setup()
    torch.cuda.set_per_process_memory_fraction(.11)
    raw,base,field,ev,rgb,d,k,T=inside.sensor(s)
    folder=inside.DEST/"maps"/s
    table={q["arm"]:q for q in json.loads((folder/"sealed.json").read_text())}
    ids,rows=predictions(s)
    ids=ids.long()
    collector=inside.Collector(DEST/"maps"/s,s,table["protected"]["field"])
    for actor in BASE:
        fn=folder/(actor+".sgx")
        assert sha(fn)==table[actor]["field"]
        collector.put(actor,fn.read_bytes())
        g=torch.tensor(decode(fn.read_bytes()),device="cuda")
        stats=inspect(g,ids,rgb,d,k,T)
        choices=masks(rows,ids,rgb,d,ev[0],stats)
        for mode,policy in CONFIG.items():
            selected=choices[dict(sparse="strict",demand="appearance",texture="texture").get(mode,"plain")]
            extra,owner=splats(ids,rows,selected,rgb,d,k,T,return_owner=True)
            if mode=="selfcheck":
                owner=owner*0-1
            seed=.76 if mode=="warm"else 0.
            for step,value in fit(g,extra,owner,k,T,rgb,d,ev[0],policy,STEPS,seed=seed):
                if mode=="uniform":
                    amplitude=value[len(g):,10].mean() if len(value)>len(g)else 0.
                    value[len(g):,10]=amplitude
                collector.put(f"{actor}_{mode}_{step}",value,counts=(len(extra),len(value)-len(g),0,0))
    collector.finish(ARMS)


def measure(s):
    assert s in VALID
    setup()
    torch.cuda.set_per_process_memory_fraction(.12)
    folder=DEST/"maps"/s
    meta=json.loads((folder/"sealed.json").read_text())
    assert [q["arm"] for q in meta]==list(ARMS)
    rows=inside.assess(s,list(inside.probes(s)),inside.clouds(folder,meta))
    emit.save("admission_"+s,rows)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        {"build":build,"measure":measure}[sys.argv[1]](sys.argv[2])
    else:
        verify_group(ROOT,"shelter",8)
        tasks={s:(set(),"v7_birth",["build",s],[f"object_study/admission/maps/{s}/sealed.json"])for s in VALID}
        deps=set(tasks)
        tasks.update({"read_"+s:(deps,"v7_birth",["measure",s],[f"results/admission_{s}.csv"])for s in VALID})
        run(GROUP,tasks,2)
        emit.save("admission_maps",[q for s in VALID for q in json.loads((DEST/"maps"/s/"sealed.json").read_text())])
        emit.save("admission_scores",[q for s in VALID for q in read(ROOT/"results"/("admission_"+s+".csv"))])
