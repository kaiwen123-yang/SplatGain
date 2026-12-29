"""Photometric constraints for transfer to the existing write banks, aligned to the G packets."""
import json
import os
import sys
import torch
from experiments.v7_map import ROOT,setup,run,emit,sha,atomic,MODES,DEVICES,PRIVATE
from experiments.v7_route import STORE as GEOM,sensors
from experiments.v7_windows import dump,split
from experiments.v7_radiometry import KEYS
from experiments.v5_summary import verify_group
from splatgain.v7_radiometry import build
from splatgain.v7_visits import votes
from experiments.v7_visits import split as partitions

STORE=ROOT/"transfer_evidence"


def gather(s,m):
    base=GEOM/m/s
    sealed=json.loads((base/"seal.json").read_text())
    assert sha(base/"packet.pt")==sealed["packet"]
    f,b,_=torch.load(base/"packet.pt",weights_only=True,mmap=True,map_location="cpu")
    return f,b,sealed


@torch.inference_mode()
def generate(s,m):
    setup()
    torch.cuda.set_per_process_memory_fraction(.10)
    c,z,k,T,g,e,h=sensors(s,m)
    field,packed,meta=gather(s,m)
    assert meta["initial"]==h and len(T)==meta["writes"]
    f=field.cuda()
    assert torch.equal(f[:len(g)],g)
    d=torch.tensor(z.astype("f")/5000.,device="cuda")
    rgb=torch.tensor(c,device="cuda").contiguous()
    b={key:packed[key].transpose(0,1).flatten(1,2).contiguous().cuda()for key in
          ("px","id","match","depth","proposal")}
    for name in ("depth","proposal"):
        b[name]=b[name].float()
    record=build(rgb,d,k,T,f,b)
    assert set(record)==set(KEYS)
    agreement=record["mutual"].sum()
    obs=votes(f,k,T,d,rgb,partitions(s,len(T)))
    path=STORE/m/s
    path.mkdir(exist_ok=True,parents=True)
    digest=dump(path/"rgb.pt",split(record))
    visit=dump(path/"votes.pt",dict(visits=obs))
    assert int(obs[...,:10].amax())<=len(T)<2048
    row=dict(scene=s,mode=m,views=len(d),windows=meta["windows"],tokens=b["px"].numel(),
             pair=int(agreement),input=meta["packet"],image=digest,occupancy=visit,
             peak=torch.cuda.max_memory_allocated())
    atomic(path/"seal.json",row)
    print(s,m,len(d),meta["windows"],row["pair"],row["peak"])


def evidence(s,m):
    p=STORE/m/s
    sealed=json.loads((p/"seal.json").read_text())
    original=json.loads((GEOM/m/s/"seal.json").read_text())
    assert sealed["input"]==original["packet"]
    assert sha(p/"rgb.pt")==sealed["image"] and sha(p/"votes.pt")==sealed["occupancy"]
    extra=torch.load(p/"rgb.pt",weights_only=True,map_location="cuda")
    assert set(extra)==set(KEYS)
    vote=torch.load(p/"votes.pt",weights_only=True,map_location="cuda")["visits"].float()
    assert vote.shape==(original["points"],2,12)
    return extra,vote


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        generate(*sys.argv[1:])
    else:
        verify_group(ROOT,"route",38)
        tasks={m+"_"+s:(set(),"v7_views",[s,m],[f"transfer_evidence/{m}/{s}/"+k
                  for k in ("seal.json","rgb.pt","votes.pt")])for s in DEVICES for m in MODES}
        run("transfer_evidence",tasks,2)
        emit.save("transfer_evidence",[json.loads((STORE/m/s/"seal.json").read_text())
                  for m in MODES for s in DEVICES if s not in PRIVATE])
