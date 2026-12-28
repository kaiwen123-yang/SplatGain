"""Precompute what an unedited map already explains on the source footprints."""
import sys
from experiments.v5_packets import *
from experiments.v4_sources import preload
from experiments.v5_fit import packet

WIT=ROOT/"witness"


@torch.no_grad()
def build(name):
    data=packet(name)
    c,z,k,T,g=inputs(BANK/name)
    values=observe(data,c,z,k,T)
    path=WIT/name
    path.mkdir(parents=True,exist_ok=True)
    torch.save(values,path/"data.pt")
    atomic(path/"seal.json",dict(source=sha(DEST/name/"seal.json"),data=sha(path/"data.pt")))
    print(name,values.shape)


@torch.no_grad()
def observe(data,c,z,k,T,*,resident=False):
    import gsplat
    field=data["field"]
    h,w=z.shape[1:]
    K=field.new_tensor([[k[0],0,k[2]+.5],[0,k[1],k[3]+.5],[0,0,1.]])
    V=torch.linalg.inv(torch.as_tensor(T,dtype=torch.float,device="cuda"))
    evidence=[]
    for start in range(0,len(T),4):
        ids=slice(start,start+4)
        v=V[ids].contiguous()
        image,alpha,_=gsplat.rasterization(*(field[:,j].contiguous()for j in
              (slice(0,3),slice(3,7),slice(7,10),10,slice(11,14))),
              v,K[None].repeat(len(v),1,1),w,h,packed=False,eps2d=.09,near_plane=.05,
              render_mode="RGB+ED",backgrounds=v.new_full((len(v),3),.05))
        p=data["xyz"][ids,:,1:]
        local=torch.einsum("ntck,njk->ntcj",p,v[:,:3,:3])+v[:,None,None,:3,3]
        uv=local@K.T
        a,b=(uv[...,:2]/uv[...,2:].clamp_min(.001)).floor().long().unbind(-1)
        y=b.clamp(0,h-1)
        x=a.clamp(0,w-1)
        idx=torch.arange(len(v),device="cuda")[:,None,None]
        at=image[idx,y,x]
        coverage=alpha[idx,y,x,0]
        diff=(at[...,3]-local[...,2]).clamp(-.25,.25)
        color=(at[...,:3]-data["rgb"][ids,:,1:]).abs().mean(-1)
        evidence.append(torch.stack([coverage,diff,color],-1))
    values=torch.cat(evidence)
    if not resident:
        values=values.cpu()
    assert values.shape==(len(T),data["xyz"].shape[1],3,3) and torch.isfinite(values).all()
    return values


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        torch.set_num_threads(1)
        torch.cuda.set_per_process_memory_fraction(.16)
        preload()
        for s in sys.argv[1:]:
            build(s)
    else:
        groups=[list(CASES+DEV)[i::5]for i in range(5)]
        run("witness",{str(i):(set(),"v5_witness",batch,[f"witness/{n}/seal.json"for n in batch])
                       for i,batch in enumerate(groups)},5)
