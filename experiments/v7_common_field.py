"""No new fitting of the network. Every provider receives the identical post-map procedure."""
import hashlib
import sys
import torch
from experiments.v7_common_grid import providers,stage,arms
from experiments.v7_map import emit,setup,Seal,ROOT
from experiments.v5_summary import verify_group
from experiments.v7_moment_field import sealed,sensors,SCENES,load,evidence,Collector,decode,encode
from experiments.v7_field_runner import launch,location
from experiments.v7_return_quality import open_and_cover
from experiments.v7_finish_field import focus,replace
from splatgain.v7_supported_fit import fit
from splatgain.v7_moments import change


def build(s,tag):
    setup()
    torch.cuda.set_per_process_memory_fraction(.12)
    d,c,k,T,origin,base,candidate=sensors(s)
    ev=(load(s)if s in SCENES else evidence(s)[0]).float()
    group=stage(tag)
    out=Seal(group,s,"direct")if s in SCENES else Collector(location(group,s),s,hashlib.sha256(candidate).hexdigest())
    out.put("protected",base)
    out.put("candidate",candidate)
    rows=[]
    for name,(kind,key)in providers(tag).items():
        raw=sealed(s,kind,key)
        g=d.new_tensor(decode(raw))
        opened,tight,n=open_and_cover(g,d,c,k,T,ev)
        training=fit(tight,g,c.float()/255.,d,k,T,ev,(24,48),preserve=True)
        step,q,loss=next(training)
        training.close()
        assert step==24 and torch.isfinite(q).all()
        fitted=encode(q.cpu().numpy())
        with torch.no_grad():
            y=d.new_tensor(decode(fitted))
            allowed,_=focus(y,k,T,ev)
            finish=replace(fitted,change(y,allowed,2,"two"))
        for phase,item in (("source",raw),("open",opened),("filled",tight),("fit",fitted),("finish",finish)):
            label=name+"__"+phase
            out.put(label,item)
        rows.append(dict(scene=s,arm=name,source=hashlib.sha256(raw).hexdigest(),final=hashlib.sha256(finish).hexdigest(),
           steps=step,passes=8,old=len(g),new=n,writes=len(T),peak=torch.cuda.max_memory_allocated(),loss=loss))
        print(tag,s,name,len(g),n,round(loss,6),flush=True)
    out.finish(arms(tag))
    emit.save(group+"_edits_"+s,rows)


if __name__=="__main__":
    tag=sys.argv[1]
    group=stage(tag)
    source=providers(tag)["joint"][0]
    if len(sys.argv)==2:
        for k in set(t for t,v in providers(tag).values()):
            verify_group(ROOT,k,16)
    launch("v7_common_field",group,arms(tag),lambda s:build(s,tag),source,workers=2,parameters=(tag,))
