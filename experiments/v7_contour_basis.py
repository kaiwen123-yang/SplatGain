"""Equal image sequences, frozen optimizer and fixed 288-step endpoints for four internal objects."""
import os
import sys
import json
import time
import torch
from experiments.v7_map import ROOT,setup,run,emit,sha,read
from experiments.v7_inner import Collector
from experiments.v7_scanbank import source as sensor,sealed,evidence
from experiments.v7_protocol import PLACE
from experiments.v5_summary import verify_group
from splatgain.v5_wire import decode
from splatgain.v7_reveal import fit,geometry

HERE=ROOT/"contour_bank"
STAGE="contour_basis"
TAGS=("rgbd","strict")
ORDER=("source","enriched",*(f"{k}_{j}"for k in TAGS for j in (48,144,288)))


def train(s):
    if s not in PLACE:
        raise ValueError("only the calibration split")
    setup()
    torch.cuda.set_per_process_memory_fraction(.12)
    c,z,k,T,_=sensor(s)
    raw=sealed(s,"protected.sgx")
    g=torch.tensor(decode(raw.read_bytes()),device="cuda")
    d=torch.tensor(z.astype("f")/5000.,device=g.device)
    rgb=torch.tensor(c,device=g.device).float()/255.
    ev=evidence(s)[0].float()
    extra=geometry(rgb,d,k,T,ev)
    proposed=torch.cat([g,extra])
    output=Collector(HERE/s,s,sha(raw))
    output.put("source",raw.read_bytes())
    output.put("enriched",proposed)
    rows=[]
    for name in TAGS:
        start=time.monotonic()
        for step,field,error in fit(proposed,rgb,d,k,T,ev,name,(48,144,288)):
            tag=name+"_"+str(step)
            assert torch.isfinite(field).all()
            output.put(tag,field,elapsed=time.monotonic()-start)
            rows.append(dict(scene=s,arm=tag,step=step,loss=error,points=len(field),
                             peak=torch.cuda.max_memory_allocated()))
            print(s,name,step,error,len(field),flush=True)
    output.finish(ORDER)
    emit.save(STAGE+"_"+s,rows)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        train(sys.argv[1])
    else:
        verify_group(ROOT,"aperture_data",24)
        run(STAGE,{s:(set(),"v7_contour_basis",[s],[f"contour_bank/{s}/sealed.json",f"results/{STAGE}_{s}.csv"])for s in PLACE},2)
        emit.save(STAGE,[q for s in PLACE for q in read(ROOT/f"results/{STAGE}_{s}.csv")])
        emit.save(STAGE+"_maps",[q for s in PLACE for q in json.loads((HERE/s/"sealed.json").read_text())])
