"""On four interior calibration objects, check where stereo insertions damage gap visibility."""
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

GROUP="shelter"
DEST=inside.HERE/GROUP
BASE=("protected","joint_main")
MODES="plain unique strict holes independent small demand absent appearance supported guarded conservative texture agreement narrow opaque shuffle".split()
ARMS=BASE+tuple(source+"_"+k for source in BASE for k in MODES)


@torch.inference_mode()
def build(s):
    assert s in VALID
    setup()
    torch.cuda.set_per_process_memory_fraction(.11)
    raw,base,field,ev,rgb,d,k,T=inside.sensor(s)
    folder=inside.DEST/"maps"/s
    old={q["arm"]:q for q in json.loads((folder/"sealed.json").read_text())}
    ids,rows=predictions(s)
    ids=ids.long()
    collector=inside.Collector(DEST/"maps"/s,s,old["protected"]["field"])
    for actor in BASE:
        fn=folder/(actor+".sgx")
        assert sha(fn)==old[actor]["field"]
        collector.put(actor,fn.read_bytes())
        current=torch.tensor(decode(fn.read_bytes()),device="cuda")
        stats=inspect(current,ids,rgb,d,k,T)
        choices=masks(rows,ids,rgb,d,ev[0],stats)
        for key in MODES:
            selected=choices[key] if key in choices else choices["guarded"]
            extra=splats(ids,rows,selected,rgb,d,k,T,width=.32 if key=="narrow"else .54,
                      amplitude=.93 if key=="opaque"else .76,permutation=key=="shuffle")
            output=torch.cat([current,extra])
            collector.put(actor+"_"+key,output,counts=(int(selected.sum()),len(extra),0,0))
    collector.finish(ARMS)


def measure(s):
    assert s in VALID
    setup()
    torch.cuda.set_per_process_memory_fraction(.125)
    folder=DEST/"maps"/s
    meta=json.loads((folder/"sealed.json").read_text())
    assert [q["arm"]for q in meta]==list(ARMS)
    rows=inside.assess(s,list(inside.probes(s)),inside.clouds(folder,meta))
    emit.save("shelter_"+s,rows)


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)>1:
        {"build":build,"measure":measure}[sys.argv[1]](sys.argv[2])
    else:
        verify_group(ROOT,"stereo",48)
        verify_group(ROOT,"own_inner",8)
        tasks={s:(set(),"v7_shelter",["build",s],[f"object_study/shelter/maps/{s}/sealed.json"])for s in VALID}
        deps=set(tasks)
        tasks.update({"read_"+s:(deps,"v7_shelter",["measure",s],["results/shelter_"+s+".csv"])for s in VALID})
        run(GROUP,tasks,2)
        emit.save("shelter_maps",[q for s in VALID for q in json.loads((DEST/"maps"/s/"sealed.json").read_text())])
        emit.save("shelter_scores",[q for s in VALID for q in read(ROOT/"results"/("shelter_"+s+".csv"))])
