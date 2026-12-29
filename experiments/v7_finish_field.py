"""Interior footprint reconstruction *after* the short supported adjustment, keeping centres and colour bits."""
import hashlib
import numpy as np
import torch
from experiments.v7_map import setup,emit,Seal
from experiments.v7_finish_grid import STAGE,BASES,ARMS
from experiments.v7_field_runner import location,launch
from experiments.v7_moment_field import sealed,sensors,SCENES,load,evidence,Collector,decode
from splatgain.v7_sculpt import render,camera
from splatgain.v7_contour import masks,track,policies
from splatgain.v7_moments import change
from splatgain.v5_wire import TYPE


def replace(code,field):
    b=bytearray(code[:-32])
    t=np.frombuffer(b,TYPE,offset=40)
    q=field.cpu().numpy()
    t["s"]=q[:,7:10]
    t["rgba"][:,0]=np.rint(q[:,10]*255.).clip(0,255)
    return bytes(b)+hashlib.sha256(b).digest()


def focus(g,k,T,ev):
    K,V=camera(k,T,g)
    mass=g.new_zeros(len(g),6)
    counts=g.new_zeros(len(g),6)
    for i in range(0,len(V),3):
        sl=slice(i,i+3)
        z=ev[sl]
        planes=masks(z,z.new_full(z.shape[:-1],-1.))
        _,_,meta=render(g,V[sl],K,*z.shape[1:3])
        signal=track(meta,planes)
        mass+=signal.sum(0)
        counts+=(signal>.02).sum(0)
    policy=policies(mass,counts)
    return 1.-policy["twice"],1.-policy["local"]


@torch.inference_mode()
def build(s):
    setup()
    torch.cuda.set_per_process_memory_fraction(.105)
    d,rgb,k,T,g,base,candidate=sensors(s)
    ev=load(s)if s in SCENES else evidence(s)[0]
    sink=Seal(STAGE,s,"direct")if s in SCENES else Collector(location(STAGE,s),s,hashlib.sha256(candidate).hexdigest())
    rows=[]
    for a,v in (("protected",base),("candidate",candidate),("network",sealed(s,"supported_field","network"))):
        sink.put(a,v)
    for key,initial in BASES.items():
        code=sealed(s,"supported_field",initial)
        x=d.new_tensor(decode(code))
        twice,local=focus(x,k,T,ev)
        options=(("source",None,1,"none"),("area",twice,2,"area"),("two",twice,2,"two"),
                 ("half",twice*.5,2,"two"),("same",torch.ones_like(twice),2,"two"),
                 ("four",twice,4,"two"),("local",local,2,"two"))
        for tag,dose,n,law in options:
            name=key+"__"+tag
            raw=code if dose is None else replace(code,change(x,dose,n,law))
            y=decode(raw)
            sink.put(name,raw)
            diff=(y[:,7:11]!=x[:,7:11].cpu().numpy()).any(-1)
            rows.append(dict(scene=s,arm=name,source=initial,points=len(y),changed=int(diff.sum()),
                  allowed=0 if dose is None else int((dose>0.).sum()),multiplicity=n,sha=hashlib.sha256(raw).hexdigest()))
        print(s,key,len(g),len(x),torch.cuda.max_memory_allocated(),flush=True)
    sink.finish(ARMS)
    emit.save(STAGE+"_edits_"+s,rows)


if __name__=="__main__":
    launch("v7_finish_field",STAGE,ARMS,build,"supported_field")
