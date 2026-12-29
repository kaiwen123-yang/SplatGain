"""Short geometric and photographic recovery after a real aperture edit, using only writer cameras."""
import hashlib
import time
import torch
from experiments.v7_supported_grid import SOURCES,STAGE,TREATMENTS,STEPS,ARMS
from experiments.v7_field_runner import launch,location
from experiments.v7_moment_field import sealed,setup,sensors,load,evidence,emit,SCENES,Seal,Collector,decode
from splatgain.v7_reveal import fit as previous
from splatgain.v7_supported_fit import fit


def build(s):
    setup()
    torch.cuda.set_per_process_memory_fraction(.15)
    d,c,k,T,origin,base,candidate=sensors(s)
    ev=(load(s)if s in SCENES else evidence(s)[0]).float()
    rgb=c.float()/255.
    target=Seal(STAGE,s,"direct")if s in SCENES else Collector(location(STAGE,s),s,hashlib.sha256(candidate).hexdigest())
    original={k:sealed(s,*v)for k,v in SOURCES.items()}
    assert original["candidate"]==candidate
    target.put("protected",base)
    for key,code in original.items():
        target.put(key,code)
    network=d.new_tensor(decode(original["network"]))
    rows=[]
    for name,methods in TREATMENTS.items():
        g=d.new_tensor(decode(original[name]))
        anchor=origin if name in ("candidate","geometry")else network
        for kind in methods:
            start=time.monotonic()
            if kind in ("constrained","adaptive"):
                trial=fit(g,anchor,rgb,d,k,T,ev,STEPS,preserve=kind=="constrained")
            else:
                trial=previous(g,rgb,d,k,T,ev,kind,STEPS)
            for step,field,loss in trial:
                assert torch.isfinite(field).all()
                arm=f"{name}_{kind}_{step}"
                target.put(arm,field)
                rows.append(dict(scene=s,arm=arm,source=name,rule=kind,steps=step,points=len(g),writes=len(T),
                     optimized_views=step*3,loss=loss,elapsed=time.monotonic()-start,peak=torch.cuda.max_memory_allocated()))
            print(s,name,kind,step,round(loss,4),round(time.monotonic()-start,3),flush=True)
    target.finish(ARMS)
    emit.save(STAGE+"_edits_"+s,rows)


if __name__=="__main__":
    launch("v7_supported_field",STAGE,ARMS,build,"gap_field")
