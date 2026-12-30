"""Independent, development-only geometry controls. Builder has no access to evaluation views."""
import hashlib
import sys
import json
import torch
import numpy as np
from lz4.frame import decompress
from experiments.v4_queue import ROOT,run,sha,atomic
from experiments.v4_sources import read,legacy
from experiments.v4_controls import save
from experiments.v7_cr_common import COR,HOME,init,gpu,map_bytes
from splatgain.v5_wire import encode,decode

SOURCES=("sparse","dense")
CASES=("sample","visible","surface","budget","larger")
REUSE=("active_only","reactivate","reactivate_wide")
NAMES=REUSE+tuple(a+"_"+b for a in SOURCES for b in CASES)
DEST=HOME/"fields"


def cloud(n,which):
    from experiments.v3j_protocol import keep,lap
    root=COR/"paths"/str(n)
    K=np.load(root/"K.npy")
    with np.load(root/"track.npz")as data:
        ids=data["ids"]
        T=data["poses"]
    assert np.array_equal(ids,keep(n))and all(lap(i)!=n for i in ids)
    step=4 if which=="sparse"else 14
    if which=="sparse":
        T=T[ids%32==0]
        ids=ids[ids%32==0]
    labels=gpu([lap(i)for i in ids],torch.long)
    assert labels.unique().numel()==2
    hashes={int(t["id"]):t["sha"]for t in read(root/"list.csv")}
    D=torch.empty((len(ids),480,640),device="cuda",dtype=torch.int32)
    x,y=np.meshgrid(np.arange(1,640,step),np.arange(1,480,step))
    colors=[]
    for j,i in enumerate(ids):
        raw=decompress((root/"frames"/str(i)).read_bytes())
        assert hashlib.sha256(raw).hexdigest()==hashes[i] and len(raw)==1536000
        colors.append(np.frombuffer(raw,np.uint8,count=921600).reshape(480,640,3)[y,x])
        D[j].copy_(torch.from_numpy(np.frombuffer(raw,"<u2",offset=921600).reshape(480,640).astype("i")))
    rgb=gpu(np.stack(colors),torch.uint8).flatten(1,2)
    return gpu(T),K,D,gpu(x.flatten(),torch.long),gpu(y.flatten(),torch.long),rgb,labels


def collect(T,K,D,x,y,rgb,labels):
    # Select 6 cameras per writing traversal. Never count a proposal's own camera.
    cost=torch.cdist(T[:,:3,3],T[:,:3,3])+1.4*(1-T[:,:3,2]@T[:,:3,2].T)
    cost.fill_diagonal_(torch.inf)
    close=torch.cat([cost.masked_fill(labels[None]!=j,torch.inf).argsort(1)[:,:6]for j in labels.unique()],1)
    fx,fy,cx,cy=K.ravel()[[0,4,2,5]]
    results=[]
    for start in range(0,len(T),max(1,80000//len(x))):
        block=slice(start,start+max(1,80000//len(x)))
        a=D[block]
        m=a[:,y,x]>0
        j,u=torch.where(m)
        i=j+start
        xx,yy=x[u],y[u]
        depth=a[j,yy,xx].float()*.001
        sx,sy=(xx-cx)/fx,(yy-cy)/fy
        R=T[i,:3,:3]
        ray=torch.stack([sx,sy,torch.ones_like(depth)],1)
        rotate=lambda v:(R@v[:,:,None]).squeeze(2)
        direction=rotate(ray)
        X=direction*depth[:,None]+T[i,:3,3]
        def sample(dx,dy):
            return a[j,(yy+dy).clamp(0,479),(xx+dx).clamp(0,639)].float()*.001
        l,r,t,b=sample(-3,0),sample(3,0),sample(0,-3),sample(0,3)
        valid=torch.stack([(z-depth).abs() for z in (l,r,t,b)]).amax(0)<(.035+.022*depth)
        nx=-(r-l)*fx/(6*depth)*valid
        ny=-(b-t)*fy/(6*depth)*valid
        N=rotate(torch.stack([nx,ny,1-nx*sx-ny*sy],1))
        N=torch.nn.functional.normalize(N,dim=1)
        N=torch.where(N[:,2:]<0,-N,N)
        points=close[i]
        cameras=T[points]
        view=((X[:,None,None,:]-cameras[:,:,:3,3][:,:,None,:])@cameras[:,:,:3,:3]).squeeze(2)
        u2,v2,z2=view.unbind(-1)
        px=(fx*u2/z2.clamp_min(.1)+cx).round().long()
        py=(fy*v2/z2.clamp_min(.1)+cy).round().long()
        d=D[points,py.clamp(0,479),px.clamp(0,639)].float()*.001
        seen=(z2>.15)&(px>=0)&(px<640)&(py>=0)&(py<480)&(d>0)
        diff=d-z2
        eps=(.035+.006*z2.square()).clamp_max(.14)
        agree=seen&(diff.abs()<=eps)
        front=seen&(diff>eps)
        # A nearer measurement can occlude a candidate. A farther one contradicts it.
        weight=torch.exp(-.5*(diff/eps).square())*agree
        support=weight.sum(1)
        neg=front.float().sum(1)
        score=(1.+support)/(2.+support+1.6*neg)
        score*=.72+.28*valid
        score*=1.+.16*agree[:,:6].any(1)*agree[:,6:].any(1)
        shift=(weight*diff).sum(1)/(1.+support)
        record=torch.cat([X,N,depth[:,None],score[:,None],rgb[i,u].float()/255.,direction*shift[:,None]],1)
        results.append(record)
    return torch.cat(results)


def select(P,count,rank):
    # One preferred point per spatial cell before filling from other samples.
    loc=torch.floor(P[:,:3]/.04).long()
    assert loc.abs().amax()<2**19
    key=(loc[:,0]<<40)+(loc[:,1]<<20)+loc[:,2]
    _,reverse=key.unique(return_inverse=True)
    jitter=torch.rand(len(P),device=P.device,generator=torch.Generator(device=P.device).manual_seed(23))
    order=(P[:,7]+.1*jitter if rank else jitter).argsort(descending=True,stable=True)
    place=torch.arange(len(order),device=order.device)
    first=torch.full_like(place,len(P)).scatter_reduce_(0,reverse[order],place,"amin")
    isfirst=first[reverse[order]]==place
    ids=torch.cat([order[isfirst],order[~isfirst]])[:count]
    assert len(ids)==count
    return P[ids]


def gaussians(P,case,ratio):
    g=P.new_zeros((len(P),14))
    g[:,:3]=P[:,:3]
    if case in ("surface","budget","larger"):
        g[:,:3]+=P[:,11:14]
    x,y,z=P[:,3:6].T
    q=torch.stack([1.+z,-y,x,torch.zeros_like(x)],1)
    g[:,3:7]=torch.nn.functional.normalize(q,dim=1)
    radius=(.023+.013*P[:,6])*ratio**-.5
    g[:,7:9]=radius[:,None]
    g[:,9]=radius*.20
    g[:,10]=.63 if case in ("sample","visible")else (.24+.59*P[:,7]).clamp(.2,.95)
    g[:,11:]=P[:,8:11]
    return g.cpu().numpy()

@torch.inference_mode()
def build(n):
    init()
    folder=DEST/str(n)
    folder.mkdir(exist_ok=False,parents=True)
    old=decode(map_bytes("lap"+str(n)))
    dormant=old[:,10]==0
    positive=int((~dormant).sum())
    records=[]
    def put(name,g,writes):
        f=folder/(name+".sgx")
        f.write_bytes(encode(g))
        e=decode(f.read_bytes())
        records.append(dict(arm=name,points=len(g),active=int((e[:,10]>0).sum()),
                           writes=writes,size=f.stat().st_size,field=sha(f)))
        print(name,len(g),writes,flush=True)
    put("active_only",old[~dormant],(190,196,192)[n-1])
    for label,factor in (("reactivate",1.),("reactivate_wide",4.)):
        extra=old.copy()
        extra[dormant,10]=.65
        extra[dormant,7:10]*=factor
        put(label,extra,(190,196,192)[n-1])
    for key in SOURCES:
        with legacy():
            T,K,D,x,y,rgb,labels=cloud(n,key)
        P=collect(T,K,D,x,y,rgb,labels)
        del D,rgb
        for case in CASES:
            count=positive if case=="budget"else len(old)*(3 if case=="larger"else 1)
            chosen=select(P,count,case!="sample")
            put(key+"_"+case,gaussians(chosen,case,count/positive),len(T))
        del P,chosen
    assert [t["arm"]for t in records]==list(NAMES)
    atomic(folder/"sealed.json",records)


def sealed(n):
    folder=DEST/str(n)
    entries=json.loads((folder/"sealed.json").read_text())
    assert [t["arm"]for t in entries]==list(NAMES)
    for record in entries:
        path=folder/(record["arm"]+".sgx")
        assert sha(path)==record["field"] and path.stat().st_size==record["size"]
    return entries


@torch.inference_mode()
def grade(n):
    from experiments.v7_cr_common import inputs,Counts,certify,batches,partitions,TARGET
    from experiments.v7_relocate import saved
    from splatgain.v7_observe import render
    init()
    entries=sealed(n)
    folder=DEST/str(n)
    maps={"map":gpu(decode(map_bytes("lap"+str(n))))}
    for entry in entries:
        name=entry["arm"]
        maps[name]=gpu(decode((folder/(name+".sgx")).read_bytes()))
    r,*_=inputs(n)
    P=saved(n)["full"]
    K=gpu(r["K"])
    K[:2,2]+=.5
    count=Counts(n)
    sse={}
    for ix,Q,d,lost in batches(r,size=3):
        bands=partitions(d,lost)
        color=gpu(np.stack([np.frombuffer(decompress((TARGET/str(i)).read_bytes()),np.uint8)
                            .reshape(480,640,3)for i in r["order"][ix]]))
        base=None
        for prefix,H in (("",Q),("full_",np.where(r["valid"][ix,None,None],P[ix],Q))):
            V=gpu(np.linalg.inv(H).astype("f"))
            for name,g in maps.items():
                arm=prefix+name
                pic,a,_=render(g,V,K,480,640)
                pic[lost]=0.
                z=torch.where(a[...,0]>=.5,pic[...,3],0.).double()
                if base is None:
                    assert arm=="map"
                    base=z
                count.add(arm,z,d,base,bands)
                sse[arm]=sse.get(arm,0)+((255*pic[...,:3]).clamp(0,255).byte().float()-color).square().sum(dtype=torch.double)
    rows=count.rows()
    certify(n,rows)
    meta=[dict(arm="map",points=len(maps["map"]),active=int((maps["map"][:,10]>0).sum()),
               writes=(190,196,192)[n-1],size=72+20*len(maps["map"])),*entries]
    info=[dict(fold=n,**{k:t[k]for k in ("arm","points","active","writes","size")},
               channels=len(P)*480*640*3,sse=int(sse[t["arm"]]),full_sse=int(sse["full_"+t["arm"]]))for t in meta]
    save("cr_field_"+str(n),rows)
    save("cr_field_meta_"+str(n),info)


if __name__=="__main__":
    if sys.argv[1:]:
        {"build":build,"grade":grade}[sys.argv[1]](int(sys.argv[2]))
    else:
        jobs={}
        for n in ("1","2","3"):
            output=[f"corridor_cause/fields/{n}/"+name+".sgx" for name in NAMES]
            jobs["build"+n]=(set(),"v7_cr_field",["build",n],output+[f"corridor_cause/fields/{n}/sealed.json"])
            jobs["grade"+n]=({"build"+n},"v7_cr_field",["grade",n],
                              [f"results/cr_{s}_{n}.csv"for s in ("field","field_meta")])
        run("cr_field",jobs,3)
        for s in ("field","field_meta"):
            save("cr_"+s,[t for n in (1,2,3)for t in read(ROOT/f"results/cr_{s}_{n}.csv")])
