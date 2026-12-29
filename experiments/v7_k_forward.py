"""Compare a native K forward pass to the stored PyTorch inference, including decisions and physical writes."""
import os
import sys
import ctypes
import torch
from experiments.v7_aperture_fit import ROOT,setup,restore,MODELS,VALID,VERSIONS,window
from experiments.v7_k_equations import packed,PLACE
from experiments.v7_map import emit,run,read,sha
from splatgain.v7_aperture_net import physical,CUES


def execute(path,output,b):
    lib=ctypes.CDLL(str(PLACE/(output+".so")))
    op=lib.k_forward
    op.restype=ctypes.c_size_t
    op.argtypes=[ctypes.c_char_p,ctypes.c_int]+[ctypes.c_void_p]*9
    features=physical(b).contiguous()
    optical=packed(b)
    views=b["views"].float().contiguous()
    m=len(features)
    assert features.shape==(m,32,64,57)and views.shape==(m,32,64,8,59)and optical.shape==(m,32,64,37)
    assert all(t.is_cuda and t.is_contiguous()and t.dtype==torch.float32 for t in (features,optical,views))
    val={name:features.new_empty(m,*shape)for name,shape in zip(
          ("decisions","prior","updated","old","birth","pose"),
          ((32,64,7),(32,64,20),(32,64,20),(32,8),(32,64),(6,)),strict=True)}
    torch.cuda.synchronize()
    size=op(os.fsencode(path),m,*(t.data_ptr()for t in (features,views,optical,*val.values())))
    assert size>0 and all(torch.isfinite(a).all()for a in val.values())
    return val,size


@torch.inference_mode()
def check(kind,engine,j):
    setup()
    actors=read(ROOT/"results"/f"k_native_export_{j}.csv")
    export,=[q for q in actors if q["kind"]==kind]
    net,h=restore(kind,j)
    file=PLACE/f"{kind}_{j}.sgk"
    assert h==export["model"]and sha(file)==export["file"]
    rows=[]
    for s in VALID:
        layers=[window(s,v,i,i%3)[0]for v in VERSIONS for i in (1,7,14)]
        b={k:torch.cat([r[k]for r in layers])for k in CUES}
        actual,peak=execute(file,engine,b)
        with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
            q=net(b)
        q["decisions"]=torch.cat([q["layer"],q["cause"]],-1)
        for idx in range(len(layers)):
            r=dict(scene=s,kind=kind,variant=VERSIONS[idx//3],frame=(1,7,14)[idx%3],seed=j,
                   sites=2048,working_bytes=peak)
            for k,t in actual.items():
                error=(t[idx]-q[k][idx]).abs()
                r[k+"_mean"]=float(error.mean())
                r[k+"_max"]=float(error.max())
            for a,sl in (("layer",slice(0,3)),("cause",slice(3,7))):
                first=q[a][idx];other=actual["decisions"][idx,...,sl]
                changed=first.argmax(-1)!=other.argmax(-1)
                margin=first.topk(2,-1).values
                r[a+"_different"]=int(changed.sum())
                r[a+"_clear"]=int((changed&(margin[...,0]-margin[...,1]>.1)).sum())
                r[a+"_probability"]=float(abs(first.softmax(-1)-other.softmax(-1)).max())
            rows.append(r)
        print(s,kind,r["prior_mean"],r["decisions_mean"],r["layer_different"],r["cause_different"],flush=True)
    emit.save(f"k_{engine}_{j}_{kind}",rows)


if __name__=="__main__":
    os.umask(0o077)
    engine=sys.argv[1]
    assert engine.isidentifier()
    j=int(sys.argv[2])
    if len(sys.argv)>3:
        check(sys.argv[3],engine,j)
    else:
        key=f"k_{engine}_{j}"
        run(key,{k:(set(),"v7_k_forward",[engine,str(j),k],[f"results/{key}_{k}.csv"])for k in MODELS},2)
        emit.save(key,[r for k in MODELS for r in read(ROOT/f"results/{key}_{k}.csv")])
