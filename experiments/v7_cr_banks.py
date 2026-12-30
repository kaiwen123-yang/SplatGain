"""Separate the base and secondary surfaces before deciding which depth to expose.
A single two-bank file fits the old byte limit. No query is used to select its contents.
"""
import sys
import json
import struct
from experiments.v7_cr_common import (init,gpu,inputs,map_bytes,decode,batches,partitions,Counts,
        save,certify,TARGET,decompress,read,np,torch,ROOT,HOME,sha)
from experiments.v4_queue import run,atomic
from experiments.v7_relocate import saved
from experiments.v7_cr_field import DEST,sealed
from splatgain.v5_wire import encode
from splatgain.v7_observe import render

BANKS=HOME/"banks"
ARMS=("sparse_visible","dense_sample","dense_visible","dense_surface")


def unpack(data):
    size=struct.unpack_from("<I",data)[0]
    return decode(data[4:4+size]),decode(data[4+size:])


def build(n):
    sealed(n)
    out=BANKS/str(n)
    out.mkdir(parents=True,exist_ok=False)
    data=map_bytes("lap"+str(n))
    original=decode(data)
    retained=original[original[:,10]>0]
    first=encode(retained)
    spare=len(original)-len(retained)-4
    info=[]
    for name in ARMS:
        extra=decode((DEST/str(n)/(name+".sgx")).read_bytes())
        assert len(extra)==len(original)
        # Spatial support was ranked during construction. Keep its original priority.
        payload=struct.pack("<I",len(first))+first+encode(extra[:spare])
        file=out/(name+".bin")
        file.write_bytes(payload)
        a,b=unpack(file.read_bytes())
        assert len(payload)==len(data)-4 and len(a)==len(retained) and len(b)==spare
        info.append(dict(arm=name,base=len(a),support=len(b),size=len(payload),old=len(data),field=sha(file)))
    atomic(out/"sealed.json",info)


def reopen(n):
    folder=BANKS/str(n)
    items=json.loads((folder/"sealed.json").read_text())
    assert [v["arm"]for v in items]==list(ARMS)
    result={}
    first=None
    for v in items:
        path=folder/(v["arm"]+".bin")
        assert sha(path)==v["field"] and path.stat().st_size==v["size"]
        a,b=unpack(path.read_bytes())
        if first is None:
            first=a
        assert np.array_equal(a,first)
        result[v["arm"]]=b
    return first,result,items


@torch.inference_mode()
def grade(n):
    init()
    first,extra,items=reopen(n)
    old=gpu(first)
    second={name:gpu(q)for name,q in extra.items()}
    original=gpu(decode(map_bytes("lap"+str(n))))
    r,*_=inputs(n)
    P=saved(n)["full"]
    K=gpu(r["K"])
    K[:2,2]+=.5
    count=Counts(n)
    quality={}
    for ix,Q,d,lost in batches(r,size=4):
        bands=partitions(d,lost)
        truth=gpu(np.stack([np.frombuffer(decompress((TARGET/str(i)).read_bytes()),np.uint8)
                            .reshape(480,640,3)for i in r["order"][ix]]))
        base=None
        for prefix,H in (("",Q),("full_",np.where(r["valid"][ix,None,None],P[ix],Q))):
            V=gpu(np.linalg.inv(H).astype("f"))
            def read_map(g):
                pic,alpha,_=render(g,V,K,480,640)
                pic[lost]=0.
                alpha[lost]=0.
                a=alpha[...,0]
                return torch.where(a>=.5,pic[...,3],0.).double(),pic[...,:3],a
            def record(name,z,c,mask=None):
                arm=prefix+name
                count.add(arm,z,d,base,bands)
                err=((255*c).clamp(0,255).byte().float()-truth).square().sum(dtype=torch.double)
                changed=0 if mask is None else mask.sum()
                quality[arm]=quality.get(arm,0)+torch.stack([err,err*0+changed])
            ref,col,_=read_map(original)
            if base is None:
                base=ref
            record("map",ref,col)
            old_z,old_c,_=read_map(old)
            record("kept",old_z,old_c)
            for name,support in second.items():
                g=torch.cat([old,support])
                fused,rgb,_=read_map(g)
                record(name+"_merged",fused,rgb)
                z,c,a=read_map(support)
                valid=z>0
                # Remove the partial-alpha background term when selecting a separate surface.
                corrected=(c-.05*(1.-a[...,None]))/a[...,None].clamp_min(.5)
                for label,mask in (("fill",valid&(old_z==0)),("any",valid),
                            ("strong",valid&((old_z==0)|(a>=.85))),
                            ("behind",valid&((old_z==0)|(z>old_z+.05)))):
                    depth=torch.where(mask,z,old_z)
                    color=torch.where(mask[...,None],corrected,old_c)
                    record(name+"_"+label,depth,color,mask)
    rows=count.rows()
    certify(n,rows)
    save("cr_banks_"+str(n),rows)
    table=[dict(fold=n,arm=k,channels=len(P)*480*640*3,sse=int(v[0]),switches=int(v[1]))for k,v in quality.items()]
    save("cr_bank_rgb_"+str(n),table)
    save("cr_bank_size_"+str(n),[dict(fold=n,**{k:v for k,v in t.items()if k!="field"})for t in items])


if __name__=="__main__":
    if sys.argv[1:]:
        {"build":build,"grade":grade}[sys.argv[1]](int(sys.argv[2]))
    else:
        jobs={}
        tables=("banks","bank_rgb","bank_size")
        for n in ("1","2","3"):
            output=[f"corridor_cause/banks/{n}/"+name+".bin" for name in ARMS]
            jobs["build"+n]=(set(),"v7_cr_banks",["build",n],output+[f"corridor_cause/banks/{n}/sealed.json"])
            jobs["grade"+n]=({"build"+n},"v7_cr_banks",["grade",n],
                              [f"results/cr_{s}_{n}.csv"for s in tables])
        run("cr_banks",jobs,3)
        for s in tables:
            save("cr_"+s,[t for n in (1,2,3)for t in read(ROOT/f"results/cr_{s}_{n}.csv")])
