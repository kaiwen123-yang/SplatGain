"""Compare native mixed-precision attention to each residual and logit tensor under real sensor inputs."""
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np
import torch

from experiments.v3aw_weights import ROOT,OUT,RUN,restore,read,digest,publish
from splatgain.v3ah_choices import Board
from splatgain.v3au_rays import packet

BIN=ROOT/"native/check_layers"


def error(a,b):
    assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    u,v=a.ravel().astype(float),b.ravel().astype(float)
    e=np.linalg.norm(u-v)
    norm=np.linalg.norm(u)
    return dict(elements=len(u),rms=float(e/np.sqrt(len(u))),max_abs=float(np.max(abs(u-v))),
                relative=float(e/norm),cosine=float((u@v)/(norm*np.linalg.norm(v))))


@torch.no_grad()
def evaluate(q,data,exposure):
    family,kind,seed=q["family"],q["kind"],int(q["seed"])
    net,_=restore(family,kind,seed)
    net=net.cuda()
    stash={}
    def hook(name):
        def copy(module,inputs,out):
            stash[name]=out.detach().float().cpu().numpy()
        return copy
    for j,layer in enumerate(net.layers):
        layer.register_forward_hook(hook("layer"+str(j)))
    for j,head in enumerate(net.heads):
        head.register_forward_hook(hook("head"+str(j)))
    def capture(module,inputs):
        stash["message"]=inputs[0].detach().float().cpu().numpy()
    net.message.register_forward_pre_hook(capture)
    b=Board(**data["board"]).to("cuda")
    args=[b,data["features"].cuda()]
    if family=="au":
        args.append(packet(data["rays"],"cuda"))
    with torch.autocast("cuda",torch.bfloat16):
        net(*args,temperature=.4,hard=True)
    X=data["features"][:exposure].numpy()
    M=stash["message"][:exposure]
    assert len(X)==len(M)==exposure and M.shape[-1]==int(q["channels"])
    model=ROOT/f"weights/{family}_{kind}_{seed}.sgnet"
    assert q["export"]==digest(model)
    with tempfile.TemporaryDirectory(dir=RUN/"tmp") as tmp:
        src,dst=Path(tmp)/"features.bin",Path(tmp)/"readout.bin"
        src.write_bytes(struct.pack("<i",len(X))+X.astype("<f4").tobytes()+M.astype("<f4").tobytes())
        cmd=[BIN,model,src,dst]
        text=subprocess.check_output(cmd,text=True)
        assert text.split()[:2]==["model",q["export"]]
        values=np.fromfile(dst,dtype="<f4")
        records=[]
        n=exposure*192
        assert values.size==n*(768*6+2*9)
        hidden=values[:n*768*6].reshape(6,exposure,192,768)
        scores=values[n*768*6:].reshape(2,exposure,192,9)
        for j in range(8):
            key=("layer"+str(j)) if j<6 else ("head"+str(j-6))
            ref=stash[key][:exposure]
            if j>=6:
                ref=4.*np.tanh(ref/4.)
            x=error(ref,hidden[j] if j<6 else scores[j-6])
            records.append(dict(family=family,kind=kind,seed=seed,frames=exposure,stage=key,
                                 input=digest(src),binary=digest(BIN),model=q["export"],**x))
        if family=="ah" and kind=="joint" and exposure==12:
            for name in ("short","trailing"):
                corrupt=Path(tmp)/name
                corrupt.write_bytes(src.read_bytes()[:-4] if name=="short" else src.read_bytes()+b"!bad")
                status=subprocess.run([BIN,model,corrupt,Path(tmp)/"bad"],capture_output=True)
                assert status.returncode==1 and b"unexpected packet length" in status.stderr
                assert not (Path(tmp)/"bad").exists()
            broken=Path(tmp)/"bad.sgnet"
            broken.write_bytes(b"SGTX0001"+bytes(50))
            status=subprocess.run([BIN,broken,src,Path(tmp)/"bad"],capture_output=True)
            assert status.returncode==1 and b"invalid network size" in status.stderr
        print(family,kind,exposure,round(max(r["relative"] for r in records),6),
              round(min(r["cosine"] for r in records),7),round(max(r["max_abs"] for r in records[-2:]),6),flush=True)
        return records


def main():
    rows=read(OUT/"ah_weights_11.csv")+read(OUT/"au_weights_11.csv")
    assert len(rows)==10
    values=[]
    for frames in (12,17):
        if frames==12:
            source=RUN/"alternatives/examples/2_xyz/000.pt"
            data=torch.load(source,weights_only=True,map_location="cpu")
            del data["target"]
            data["rays"]=torch.load(RUN/"rays/training/2_xyz/000.pt",map_location="cpu",weights_only=True)
        else:
            data=torch.load(RUN/"rays/development/1_desk2/source.pt",weights_only=True,map_location="cpu",mmap=True)
        for q in rows:
            if frames==17 and q["kind"] not in ("joint","pool"):
                continue
            values.extend(evaluate(q,data,frames))
    assert len(values)==112
    publish(OUT,"layers",values)
    assert all(q["relative"]<.02 and q["cosine"]>.9998 for q in values)
    assert max(q["max_abs"] for q in values if q["stage"].startswith("head")) < .125
    print("checked",len(values),"groups",sum(q["elements"] for q in values),flush=True)


if __name__=="__main__":
    assert __debug__
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.05)
    main()
