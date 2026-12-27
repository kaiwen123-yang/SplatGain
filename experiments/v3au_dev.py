"""One immutable candidate and camera problem per fr1 sequence. Never reads evaluation frames."""
import sys
import time
import cv2
import torch

from experiments.v3au_inputs import ROOT, OUT, ray_table, verify_memory, LIB, encoding
from experiments.v3ah_examples import DEV, stored, tensor_id, example, read, publish, digest, load
from experiments.v3ae_scene import construct, Source
from experiments.v3ah_fit import version
from splatgain.v3ae_factors import Factors
from splatgain.v3ah_choices import Board

STORE = ROOT/"development"


@torch.no_grad()
def seal(s):
    if s not in DEV:
        raise ValueError("development sources only")
    dst = STORE/s
    dst.mkdir(exist_ok=True,parents=True)
    path = dst/"source.pt"
    if (dst/"receipt.csv").exists():
        check(s)
        return
    start = time.monotonic()
    data,meta = load("smooth",s)
    src = construct(data)
    obj = example(data,source=src)
    obj["factors"] = vars(src.factors)
    obj["initial"] = src.initial
    depth = data.depth.cpu().numpy().reshape(-1,120,160)
    torch.cuda.synchronize()
    base = time.monotonic()
    obj["rays"] = ray_table(obj,depth,workers=4)
    stamp = time.monotonic()
    stored(path,obj)
    back = torch.load(path,map_location="cpu",weights_only=True,mmap=True)
    keys = ("features","field","owner","T","K","initial")
    columns = {key:tensor_id(back[key]) for key in keys}
    for key in keys:
        assert columns[key]==tensor_id(obj[key])
    control = verify_memory(back,back["rays"])
    row = dict(**meta,**columns,**control,
               library=digest(LIB),source_code=version(),rays_code=encoding(),source=digest(path),
               bytes=path.stat().st_size,proposal_s=base-start,table_s=stamp-base)
    publish(dst,"receipt",[row])
    print("sealed",s,meta["writes"],path.stat().st_size,control,flush=True)


def check(s):
    root = STORE/s
    r, = read(root/"receipt.csv")
    assert r["scene"]==s and r["domain"]=="smooth" and r["source"]==digest(root/"source.pt")
    assert (r["library"],r["source_code"],r["rays_code"])==(digest(LIB),version(),encoding())
    return r


def restore(s):
    r = check(s)
    obj = torch.load(STORE/s/"source.pt",map_location="cpu",weights_only=True,mmap=True)
    data,meta = load("smooth",s)
    assert all(str(value)==r[key] for key,value in meta.items())
    assert torch.equal(obj["T"],data.T.cpu()) and torch.equal(obj["K"],data.K.cpu())
    for key in ("features","field","owner","T","K","initial"):
        assert tensor_id(obj[key])==r[key]
    b = Board(**obj["board"]).to("cuda")
    f = Factors(**{k:v.cuda() for k,v in obj["factors"].items()})
    src = Source(obj["field"].cuda(),obj["direction"].cuda(),obj["owner"].cuda(),
                 data,f,obj["initial"].cuda(),obj["old"])
    assert int(b.available[:,1].sum())==len(src.field)-src.count
    return src,b,obj["features"].cuda(),obj["rays"],meta,r


def panel():
    rows = [check(s) for s in DEV]
    assert sum(int(r["writes"]) for r in rows)==399
    assert len({r["source"] for r in rows})==4
    publish(OUT,"development",rows)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if sys.argv[1]=="panel":
        panel()
    else:
        torch.cuda.set_per_process_memory_fraction(.11)
        seal(sys.argv[1])
