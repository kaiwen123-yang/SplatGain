"""Transfer H and I to the original acquisition trajectories, including leave-one-traversal-out."""
import sys
import os
import json
from contextlib import contextmanager
import time
import torch
import fcntl
from experiments.v7_map import ROOT,setup,Seal,queue,score,DEVICES,sha
from experiments.v7_partition import PROBES
from experiments.v7_transfer_names import stage,models,experiments
from experiments.v7_protocol import PRIMARY,PLAIN,CENTER,OPEN,Trial
from experiments.v7_interpret import trajectory,predict,update
from experiments.v7_object_maps import analytic
from experiments.v7_effects import model
from experiments.v5_summary import verify_group


@contextmanager
def admit(s):
    import pynvml as nv
    # Exclusive preparation only for the very large exposure stacks on the resident GPU.
    with (ROOT/"log/transfer_memory.lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        nv.nvmlInit()
        card=nv.nvmlDeviceGetHandleByIndex(0)
        capacity=16 if s.startswith("lap") or s=="1_room" else 9
        while nv.nvmlDeviceGetMemoryInfo(card).free<capacity*2**30:
            time.sleep(5)
        nv.nvmlShutdown()
        yield


@torch.inference_mode()
def build(s,m,family,j):
    setup()
    torch.cuda.set_per_process_memory_fraction(.18)
    out=Seal(stage(family,j),s,m)
    materials=trajectory(s,m)
    folder=ROOT/"route_eval"/m/"maps"/s
    index={r["arm"]:r for r in json.loads((folder/"sealed.json").read_text())}
    def put(label,f,h="none",info=(0,0,0,0)):
        q=[int(x)for x in info]
        result=out.put(label,f,model=h,opened=q[0],eligible=q[1],shrink=q[2],wall=q[3],
             input=index["protected"]["field"])
        print(s,m,label,len(result),q,torch.cuda.max_memory_allocated())
    for k,a in (("protected","protected"),("candidate","enriched"),("analytic","analytic")):
        p=folder/(a+".sgx")
        assert sha(p)==index[a]["field"]
        put(k,p.read_bytes())
    f,n=update(materials,analytic(materials),variant="analytic",directional=True,adaptive=False,mode="landmark")
    put("analytic_direction",f,info=n)
    del f,n
    mod,_=model(family)
    for kind in models(family,j):
        params=mod.restore(kind,j)
        r,h=predict(materials,family,kind,j,params=params)
        choices=[PLAIN,PRIMARY]
        if j==11 and kind=="joint":
            choices.extend([OPEN,CENTER,Trial("norigid",update="norigid"),Trial("noold",update="noold"),
                     Trial("nonew",update="nonew"),Trial("noaxis",direction=False),Trial("mute",forward="mute")])
        for option in choices:
            t=r if option.forward=="live"else predict(materials,family,kind,j,params=params,variant=option.forward)[0]
            outcome,totals=update(materials,t,**option.options())
            label=kind+"_"+option.name if option in (PLAIN,PRIMARY)else option.name
            put(label,outcome,h,totals)
            del t,outcome
        del r,params
    out.finish(experiments(family,j))


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    family=sys.argv[1]
    j=int(sys.argv[2])
    tag=stage(family,j)
    methods=experiments(family,j)
    if sys.argv[3:]:
        task,s,m=sys.argv[3:]
        if task=="build":
            with admit(s):
                build(s,m,family,j)
        else:
            assert task=="score"
            score(tag,s,m,methods)
    else:
        verify_group(ROOT,"transfer_evidence",38)
        mod,_=model(family)
        for k in models(family,j):
            mod.verify(k,j)
        queue(tag,"v7_field",methods,scenes=DEVICES if j==11 else PROBES,
              workers=2,arguments=(family,str(j)))
