"""Strict two-lap transfer of the dense solver to fixed, capped Gaussian slots."""
from dataclasses import replace, fields
from pathlib import Path
from hashlib import sha256
import os
import json
import sys
import time
import math

import numpy as np
from lz4.frame import decompress
import torch

from experiments.v3j_protocol import verify,keep
from experiments.v3k_budget import admit
from experiments.v3i_map import package
from experiments.v3w_learn import restore
from experiments.v3v_field_score import score,collect
from experiments.v3h_stream_report import publish
from splatgain.v3w_dense import Observations, sources, pack, packet, solve_packet, points
from splatgain.v3w_field import orient,deposit,update
from splatgain.v3x_map import filtration

COR = Path(os.environ["COR"])
BASE = Path(os.environ["BASE"])
OUT = BASE/"wide_private"
PUB = Path(__file__).resolve().parents[1]/"results/v3x"
ARMS = ("limit_optical","limit_dense","limit_attention","limit_pool","limit_external")


def observations(n):
    root = COR / f"paths/{n}"
    info, rows = verify(root)
    ids = keep(n)
    assert ids==[int(r["id"]) for r in rows]
    pose = np.load(root/"track.npz")
    assert np.array_equal(pose["ids"],ids)
    cameras = pose["poses"].copy()
    K = np.load(root/"K.npy")
    K[:2,2] -= 1.
    K[:2] /= 4.
    tensor = lambda x: torch.as_tensor(x,dtype=torch.float32,device="cuda")
    parts = []
    for start in range(0,len(rows),96):
        rgb,dep = [],[]
        for r in rows[start:start+96]:
            b = decompress((root/"frames"/r["id"]).read_bytes())
            assert sha256(b).hexdigest()==r["sha"]
            rgb.append(np.frombuffer(b,"u1",count=921600).reshape(480,640,3)[1::4,1::4].copy())
            dep.append(np.frombuffer(b,"<u2",offset=921600).reshape(480,640)[1::4,1::4].copy())
        parts.append(pack(tensor(np.stack(dep).astype("i4"))*.001,tensor(np.stack(rgb))/255.,
                          tensor(cameras[start:start+96]),tensor(K)))
    values = {f.name:torch.cat([getattr(p,f.name) for p in parts]) for f in fields(Observations)
              if f.name not in ("rays","K","history")}
    data = Observations(**values,K=parts[0].K,rays=parts[0].rays,history=sources(values["T"]))
    return data,cameras[1::3],info


def slots(n,obs):
    parent = BASE/f"fields/{n}/limit_full"
    saved = json.loads((parent/"done.json").read_text())
    with np.load(parent/"field.npz") as base:
        offsets = base["offsets"].copy()
        g = np.c_[base["center"],base["quat"],np.exp(base["log_scale"]),
                  1./(1.+np.exp(-base["opacity_logit"])),base["rgb"]].astype("f")
    sites = np.load(COR/f"maps/{n}/pairs.npz")["ids"]
    proof = sha256()
    grid, mult = [], []
    for j, ids in enumerate(sites):
        with np.load(COR/f"maps/{n}/pack/{j}.npz") as p:
            xy = p["grid"].astype(int)
        index = admit(xy,ids)
        assert len(index)==offsets[j+1]-offsets[j]
        proof.update(index.astype("<i8").tobytes())
        grid.append(xy[index])
        mult.append(np.full(len(index),math.sqrt(len(xy)/len(index)),dtype="f"))
    assert proof.hexdigest()==saved["ids"]
    gid = np.concatenate(grid)
    assert gid.max()<19200 and gid.min()>=0
    idx = torch.from_numpy(gid.astype("i8")).cuda()
    which = torch.from_numpy(np.repeat(np.arange(len(sites))*3+1,np.diff(offsets))).cuda()
    assert obs.valid[which,idx].all()
    return torch.from_numpy(g).cuda(),offsets,idx,torch.from_numpy(np.concatenate(mult)).cuda(),saved["ids"]


def field(data,offsets,centers,step,net):
    panels,diagnostics = [],[]
    history = torch.zeros((len(offsets)-1,19200,4),device="cuda")
    for start in range(0,len(offsets)-1,6):
        end = min(len(offsets)-1,start+6)
        ix = torch.arange(start*3+1,end*3,3,device="cuda")
        p = packet(data,ix)
        y = solve_packet(p,net)
        z = points(p,y)
        src = z["ids"]
        frame = src//19200
        # Only retained anchor sources have Gaussian rows. Other shots may still vote.
        addr = (frame//3)*19200 + src%19200
        packet_in = dict(prior=addr,shift=z["change"],share=z["share"]*(frame%3==1))
        deposit(packet_in,history.view(-1,4),len(history)*19200)
        for l,j in enumerate(range(start,end)):
            lo,hi = offsets[j:j+2]
            sel = centers[lo:hi]
            z0 = p["q"][l,sel,2]
            w = z["width"][l,sel]*step[lo:hi]*z0 / torch.sqrt(data.K[0,0]*data.K[1,1])
            block = torch.cat([z["center"][l,sel],orient(z["normal"][l,sel]),
                         torch.stack([w,w,w*z["axial"][l,sel]],1),z["alpha"][l,sel,None],
                         z["rgb"][l,sel]],1)
            panels.append(block)
        diagnostics.append(z["twist"])
    blk = torch.from_numpy(np.repeat(np.arange(len(offsets)-1),np.diff(offsets))).cuda()
    dest = blk*19200+centers
    result = update(torch.cat(panels),dest,history.view(-1,4))
    return result,torch.cat(diagnostics)


@torch.inference_mode()
def build(n):
    folder = OUT/str(n)
    if (folder/"receipt.csv").is_file():
        return
    data,cams,meta = observations(n)
    reference,offsets,idx,step,proof = slots(n,data)
    assert len(cams)==meta["anchors"]==len(offsets)-1
    count = np.diff(offsets)
    # Coverage uses only mapping anchors. Readout cameras and their RGB-D remain unopened.
    selector = {f.name:getattr(data,f.name)[1::3] for f in fields(data) if f.name not in ("rays","K","history")}
    anchors = Observations(**selector,K=data.K,rays=data.rays,history=sources(selector["T"]))
    cumulative = []
    adjustment = None
    for arm in ARMS:
        torch.cuda.synchronize()
        start = time.monotonic()
        model = None
        parent = "analytic"
        if arm not in ("limit_dense","limit_optical"):
            model,row = restore(arm.removeprefix("limit_"),11)
            parent = row["filesha"]
        if arm=="limit_optical":
            g = reference.clone()
            twist = torch.zeros((len(cams),6),device="cuda")
            factor = filtration(anchors,g,count,math.sqrt(8.)*.7125/.66)
        else:
            g, twist = field(data,offsets,idx,step,model)
            if adjustment is None:
                assert arm=="limit_dense"
                adjustment = filtration(anchors,g,count,math.sqrt(8.))
            factor = adjustment
        g[:,7:11] *= factor
        assert g.isfinite().all() and (g[:,7:11]>0).all() and (g[:,10]<1).all()
        G = torch.cat((g[:,:7],g[:,7:10].log(),torch.logit(g[:,10:11]),g[:,11:],
                      torch.ones_like(g[:,:1])),1).cpu().numpy()
        # The counts on delivered rendering rows are markers, not optimizer support counts.
        row = dict(inputs=meta["inputs"],poses=meta["poses"],fold=n,ids=proof,
                   refolded=0,projected_extra=len(G),weights=parent)
        package(folder/arm,G,offsets,cams,row,arm)
        cumulative.append(dict(fold=n,arm=arm,candidates=proof,geometry=len(g),
                               trans_mm=1000.*float(twist[:,:3].norm(dim=-1).mean()),
                               rotation_deg=float(torch.rad2deg(twist[:,3:].norm(dim=-1)).mean()),
                               mean_scale=float(factor[:,0].mean()),mean_opacity=float(factor[:,3].mean()),
                               seconds_overlapped=time.monotonic()-start))
        del g,model
    publish(folder,"receipt",cumulative)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.15)
    if sys.argv[1]=="collect":
        from experiments import v3v_field_score as scoring
        from experiments.v3h_stream_report import read
        scoring.PUB = PUB
        collect(ARMS,folder=OUT,key="private")
        publish(PUB,"private_controls",sum((read(OUT/f"{n}/receipt.csv") for n in (1,2,3)),[]))
    elif sys.argv[1]=="map":
        build(int(sys.argv[2]))
    else:
        score(int(sys.argv[2]),ARMS,folder=OUT)
