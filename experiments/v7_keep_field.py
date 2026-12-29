"""Source-only preservation by shared physical address, including a shuffled amount control."""
import hashlib
import torch
from experiments.v7_map import setup,emit,Seal
from experiments.v7_keep_grid import STAGE,BASES,ARMS
from experiments.v7_field_runner import launch,location
from experiments.v7_moment_field import sealed,sensors,SCENES,load,evidence,Collector,decode,encode
from splatgain.v7_keep_old import plans,price,restore


@torch.inference_mode()
def build(s):
    setup()
    torch.cuda.set_per_process_memory_fraction(.10)
    d,c,k,T,g,base,raw=sensors(s)
    ev=load(s)if s in SCENES else evidence(s)[0]
    sink=Seal(STAGE,s,"direct")if s in SCENES else Collector(location(STAGE,s),s,hashlib.sha256(raw).hexdigest())
    network=sealed(s,"finish_field","network")
    for name,code in (("protected",base),("candidate",raw),("network",network)):
        sink.put(name,code)
    start=d.new_tensor(decode(network))
    n=len(start)
    rows=[]
    for key in BASES:
        code=sealed(s,"finish_field",key+"__two")
        y=d.new_tensor(decode(code))
        assert len(y)>=n
        # Sign-invariant orientation test. The previous fit did not optimize rotations.
        assert ((start[:,3:7]*y[:n,3:7]).sum(-1).abs()>.999).all()
        votes=price(start,y,k,T,d,ev)
        choices=plans(votes,n)
        for part in (slice(None,n),slice(n,None)):
            assert torch.equal(choices["roll"][part].sort().values,choices["guard"][part].sort().values)
        for a,q in dict(end=d.new_ones(len(y)),**choices).items():
            data=code if a=="end"else encode(restore(start,y,q).cpu().numpy())
            arm=key+"__"+a
            sink.put(arm,data)
            rows.append(dict(scene=s,arm=arm,points=len(y),old=n,sha=hashlib.sha256(data).hexdigest(),
                old_weight=float(q[:n].double().sum()),new_weight=float(q[n:].double().sum()),
                strong=int((q>.95).sum()),inactive=int((q<.05).sum())))
        print(s,key,len(y),torch.cuda.max_memory_allocated(),flush=True)
    sink.finish(ARMS)
    emit.save(STAGE+"_edits_"+s,rows)


if __name__=="__main__":
    launch("v7_keep_field",STAGE,ARMS,build,"finish_field")
