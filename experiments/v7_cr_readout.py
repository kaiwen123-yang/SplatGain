"""Leave RGB-D and poses fixed. Read the same field back at write and query cameras."""
import sys
from experiments.v7_cr_common import (inputs,init,draw,gpu,decode,map_bytes,batches,partitions,
        Counts,certify,save,collect,torch,np)
from experiments.v7_relocate import saved


def fields(s,seed):
    out={"map":gpu(decode(map_bytes(s))),"compact":gpu(seed)}
    for name in ("anchor","initial","pooled_empty","outer_empty"):
        out[name]=gpu(decode(map_bytes(s,name)))
    M=out["map"]
    for name,scale,opacity in (("narrow",.7,1.),("wide",1.3,1.),("fade",1.,.5),
                              ("dark",1.,1.5),("small_fade",.7,.5),("narrow_dark",.7,1.5)):
        g=M.clone()
        g[:,7:10]*=scale
        g[:,10]=(g[:,10]*opacity).clamp(0.,.999)
        out[name]=g
    return out


@torch.inference_mode()
def analyze(n):
    init()
    r,_,z,_,T,_,_,seed=inputs(n)
    f=fields("lap"+str(n),seed)
    K=r["K"]
    P=saved(n)["full"]
    def measure(Q,d,lost,count,alt=None):
        ref,_=draw(f["map"],Q,K,lost)
        bands=partitions(d,lost)
        for name,g in f.items():
            v=ref if name=="map" else draw(g,Q,K,lost)[0]
            count.add(name,v,d,ref,bands)
            if alt is not None:
                alt_v,_=draw(g,alt,K,lost)
                count.add("full_"+name,alt_v,d,ref,bands)
    count=Counts(n)
    for i in range(0,len(T),6):
        Q=T[i:i+6]
        d=gpu(z[i:i+6]//5,torch.double)*.001
        measure(Q,d,torch.zeros(len(Q),device="cuda",dtype=torch.bool),count)
    save("cr_writes_"+str(n),count.rows())
    count=Counts(n)
    for ix,Q,d,lost in batches(r):
        measure(Q,d,lost,count,np.where(r["valid"][ix,None,None],P[ix],Q))
    rows=count.rows()
    certify(n,rows)
    save("cr_readout_"+str(n),rows)


if __name__=="__main__":
    if sys.argv[1:]:
        analyze(int(sys.argv[1]))
    else:
        collect("cr_readout","v7_cr_readout",["cr_readout","cr_writes"])
