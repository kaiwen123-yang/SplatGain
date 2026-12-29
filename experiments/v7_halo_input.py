"""Collect complete, write-only projected depth hypotheses on the intermediate planes."""
import os
import sys
import json
import torch
from experiments.v7_aperture_packet import sensors,setup,packet,VALID,SCENES,OBJECTS,ROOT,sha,run,emit,atomic,evidence,read
from experiments.v5_summary import verify_group
from splatgain.v7_fused import observe
from splatgain.v7_virtual import intermediate
from splatgain.v7_halo import collect
from splatgain.v5_wire import decode

PATH=ROOT/"halo_complete"
STAGE="halo_complete"


@torch.inference_mode()
def process(s):
    if s not in OBJECTS:
        raise ValueError("development only")
    setup()
    torch.cuda.set_per_process_memory_fraction(.071)
    d,rgb,k,T,g,base,raw=sensors(s)
    if s in VALID:
        ev=evidence(s)[0].contiguous()
    else:
        initial=torch.tensor(decode(base),device=d.device)
        ev=observe(rgb,d,k,T,initial,compact=True)[0]
    Q=intermediate(T)
    info=collect(d,rgb,ev,k,T,Q)
    assert info.isfinite().all()
    table=packet(s,"middle")
    chosen=table["px"].long().flatten(1)
    extracted=info.flatten(1,2)[torch.arange(len(Q),device=d.device)[:,None],chosen]
    observed=table["levels"].float().flatten(1,2)
    subset=observed[...,2]>0.
    identical=(extracted[...,:2].half()==observed[...,[2,5]].half()).all(-1)
    assert (identical|~subset).all()
    dest=PATH/s
    dest.mkdir(parents=True,exist_ok=True)
    torch.save(info.cpu(),dest/"sensor.part")
    (dest/"sensor.part").replace(dest/"sensor.pt")
    f,r,_,support=info[...,:4].unbind(-1)
    paired=(r>f+.10)&(f>.3)
    stats=dict(scene=s,views=len(Q),samples=f.numel(),eligible=int((f>.3).sum()),doubled=int(paired.sum()),
               witnessed=int((paired&(support>=2)).sum()),selected=int(subset.sum()),matched=int((identical&subset).sum()),
               sensor=sha(dest/"sensor.pt"),peak=torch.cuda.max_memory_allocated())
    atomic(dest/"evidence.json",stats)
    print(s,stats,flush=True)


def stored(s):
    if s not in OBJECTS:
        raise ValueError("no held objects")
    folder=PATH/s
    meta=json.loads((folder/"evidence.json").read_text())
    assert sha(folder/"sensor.pt")==meta["sensor"]
    return torch.load(folder/"sensor.pt",map_location="cuda",weights_only=True,mmap=True)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        process(sys.argv[1])
    else:
        verify_group(ROOT,"registration_inputs",8)
        run(STAGE,{s:(set(),"v7_halo_input",[s],[f"{STAGE}/{s}/evidence.json"])for s in OBJECTS},1)
        emit.save(STAGE,[json.loads((PATH/s/"evidence.json").read_text())for s in OBJECTS])
