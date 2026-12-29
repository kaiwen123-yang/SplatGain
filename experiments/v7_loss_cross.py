"""Exact paired pixel transitions for the two fixed schedules. Use the same independent query and renderer."""
import sys
import os
import json
import torch
import cv2
from experiments.v7_revisit_parts import ROOT,setup,BATCH,geometry,probes,device,depth,decode,emit,sha,read,run,verify_group
from experiments.v7_loss_cross_check import INPUTS,STAGE,SCENES,KEYS


@torch.inference_mode()
def process(s,m):
    from experiments.eth_maps import planes
    setup()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.088)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    models={}
    for name,(parent,k)in INPUTS.items():
        p=ROOT/parent/m/"maps"/s
        row,=[v for v in json.loads((p/"sealed.json").read_text())if v["arm"]==k]
        path=p/(k+".sgx")
        assert sha(path)==row["field"]
        models[name]=planes(device(decode(path.read_bytes())))
    totals={k:torch.zeros(len(KEYS),device="cuda",dtype=torch.long)for k in models}
    batch=[]
    def flush():
        ctx=geometry(batch)
        initial=None
        for name,cloud in models.items():
            good,near,miss,fine=depth(cloud,ctx)
            if initial is None:
                initial=good,near,miss,fine
            b,f,h,q=initial
            masks=(ctx[4],good,fine,near,miss,b&~good,good&~b,near&~f,f&~near,miss&~h,h&~miss,
                   b&near,b&miss,q&~fine,fine&~q,ctx[5]&b&~good)
            totals[name]+=torch.stack([item.sum()for item in masks])
        batch.clear()
    for j,sample in enumerate(probes(s)):
        batch.append(sample)
        if len(batch)==BATCH:
            flush()
        if (j+1)%120==0:
            print(s,m,j+1,torch.cuda.max_memory_allocated(),flush=True)
    if batch:
        flush()
    data=[dict(scene=s,mode=m,arm=a,views=j+1,**dict(zip(KEYS,t.tolist(),strict=True)))for a,t in totals.items()]
    emit.save(f"{STAGE}_{m}_{s}",data)


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)>1:
        s,m=sys.argv[1:]
        assert s in SCENES and m in ("direct","prior")
        process(s,m)
    else:
        verify_group(ROOT,"return_watch_build",6)
        verify_group(ROOT,"spread_build",6)
        tasks={m+"_"+s:(set(),"v7_loss_cross",[s,m],[f"results/{STAGE}_{m}_{s}.csv"])
               for m in ("direct","prior")for s in SCENES}
        run(STAGE,tasks,3)
        emit.save(STAGE,[r for m in ("direct","prior")for s in SCENES for r in read(ROOT/f"results/{STAGE}_{m}_{s}.csv")])
