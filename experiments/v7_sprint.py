"""Four cold sequence deliveries. Overlap up to two seed builds with runtime preparation."""
import fcntl
import json
import os
import sys
import time
import subprocess as sp
from concurrent.futures import ThreadPoolExecutor
from experiments import v7_cycle as cold

ROOT=cold.ROOT
TUM=cold.TUM
OUT=ROOT/"sprint"
cold.OUT=OUT


def early(job,d):
    job.result()
    src=d/"tracker/mav0"
    file=d/"seed.sg16"
    app=cold.V3/"consensus/native/sgmap"
    msg=sp.check_output([app,"--input",src,"--out",file,"--stride","4","--steps","3",
                      "--visibility","6,1,12,1,1.25,2,3","--consensus","3,2,0.40"])
    rec=json.loads(msg)
    assert rec["writes"]>0
    return file


def worker(tag,j,parent=OUT,number=4):
    assert tag in ("links","light")
    folder=parent/str(j)/tag
    order=TUM[j:]+TUM[:j]
    times=[]
    start=time.monotonic()
    with ThreadPoolExecutor(1)as tracker,ThreadPoolExecutor(2)as pool,ThreadPoolExecutor(1)as pre:
        queue=[tracker.submit(cold.front,folder/s,s,False)for s in order]
        seeds=[pre.submit(early,queue[i],folder/order[i]) for i in range(number)]
        import numpy as np
        import torch
        from experiments.v7_fast import (setup,mapper,read_stream,restore,prepare,get_signals,packet,propose,
                                         detail,build_seed,build,encode)
        from splatgain.v7_rgb import correct
        from splatgain.v3x_compact import unpack
        import cv2
        cv2.setNumThreads(1)
        setup()
        fn=mapper()
        model,h=restore("joint",11)
        torch.cuda.synchronize()
        prepared=time.monotonic()-start
        with torch.inference_mode():
            for i,s in enumerate(order):
                spent=queue[i].result()
                dst=folder/s
                src=dst/"tracker/mav0"
                begin=time.monotonic()
                if i>=number:
                    future=pool.submit(build_seed,fn,src,dst/"seed.sg16",[525.,525.,319.5,239.5])
                c,z,k,T,e=read_stream(src)
                knot=pool.submit(get_signals,T,e,np.zeros((len(T),11)))
                pair=prepare(c,z)
                extra,flank=detail(c,z,k,T,pair,2500 if tag=="links"else 1152)
                g=unpack(seeds[i].result().read_bytes()) if i<number else future.result()
                joined=time.monotonic()
                b=packet(c,z,k,T,g,prepared=pair,batch=10)
                b["signals"]=torch.tensor(knot.result(),device="cuda")
                pred=propose(model,b,"live")
                torch.cuda.synchronize()
                computed=time.monotonic()
                field=build(b,pred,c,z,k,T,pair,extra,flank,rate=1 if tag=="links"else 4)
                torch.cuda.synchronize()
                colored=time.monotonic()
                adjustment=correct(field,b["g"],k,T,pair)
                field[:,11:]=(field[:,11:]+.8*adjustment).clamp(0,1)
                (dst/"field.sgx").write_bytes(encode(field.cpu().numpy()))
                del b,field,c,z,T,e,pred,pair,adjustment,g,knot,extra,flank
                stop=time.monotonic()
                print(s,spent,prepared,joined-begin,computed-joined,colored-computed,stop-colored,flush=True)
                times.append(dict(scene=s,track_s=spent,prepare_s=prepared,map_s=stop-begin,ready_s=stop-start))
    (folder/"time.json").write_text(json.dumps(times))


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]==["time"]:
        with (ROOT/"log/meter.lock").open("a")as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            cold.timed("v7_sprint","sprint_batch")
    elif sys.argv[1:]:
        if sys.argv[1]=="worker":
            a,j=sys.argv[2],int(sys.argv[3])
            if a=="go":
                cold.worker(a,j)
            else:
                worker(a,j)
        elif sys.argv[1]=="probe":
            worker("links",0,ROOT/"launch",int(sys.argv[2]))
        else:
            cold.evaluate(sys.argv[1],"sprint_batch","sprint_")
    else:
        from experiments.v4_controls import save
        from experiments.v4_queue import run
        from experiments.v4_sources import read
        jobs={"time":(set(),"v7_sprint",["time"],["results/sprint_batch.csv"])}
        jobs.update({s:({"time"},"v7_sprint",[s],["results/sprint_"+s+".csv"])for s in TUM})
        run("sprint",jobs,4)
        save("sprint_maps",[q for s in TUM for q in read(ROOT/"results"/("sprint_"+s+".csv"))])
