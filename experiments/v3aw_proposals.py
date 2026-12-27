"""Reproject the exact native old Gaussians with two reference pixel floors. No queries."""
import json
import sys
import cv2
import gsplat
import numpy as np
import torch

from experiments.v3aw_weights import ROOT,OUT,publish
from experiments.v3aq_delivery import ingest,sensors,TRACKS
from experiments.v3ae_scene import ids
from splatgain.v3w_field import orient


@torch.no_grad()
def evaluate(key):
    home=ROOT/"preflight"
    folder=home/key
    record = "entry.json" if key=="rawdesk2" else key+".json"
    info=json.loads((home/record).read_text())
    n,old=info["writes"],info["old"]
    raw,meta=ingest(TRACKS["raw"]/"external/1_desk2/mav0")
    assert all(info[k]==v for k,v in meta.items()) and info["stride"]==4
    obs=sensors(raw)
    points=np.fromfile(folder/"initial.bin","<f4").reshape(-1,11)
    positions=np.fromfile(folder/"pixels.bin","<i4")
    owner=np.fromfile(folder/"owner.bin","<i4")
    assert len(positions)==len(owner)==len(points)==info["points"]
    g=torch.from_numpy(points[:old]).cuda()
    w=g[:,6:7]
    _,occupied=ids(obs)
    assert np.array_equal(positions[:old]//19200,owner[:old]//384)
    targets=set(positions[old:].tolist())
    blocks=set((owner[old:]//2).tolist())
    gt=obs.K.clone()
    gt[:2,2]+=.5
    v=torch.linalg.inv(obs.T)
    z=obs.depth
    ix=torch.arange(19200,device=z.device).reshape(12,10,16,10).transpose(1,2).reshape(192,100)
    rows=[]
    for epsilon in (.09/16.,.09):
        selected=[]
        for start in range(0,n,5):
            end=min(start+5,n)
            k=gt[None].expand(end-start,-1,-1).contiguous()
            img,a,_=gsplat.rasterization(g[:,:3].contiguous(),orient(g[:,3:6]),
                       torch.cat([w,w,.2*w],1),g[:,7].contiguous(),g[:,8:11].contiguous(),
                       v[start:end].contiguous(),k,160,120,packed=False,eps2d=epsilon,near_plane=.05,
                       render_mode="RGB+ED",backgrounds=gt.new_full((end-start,3),.05))
            a=a.reshape(end-start,-1).clamp(0.,1.)
            d=z[start:end]
            missing=(a*(img[...,3].reshape_as(a)-d)/(.025+.008*d.square()).clamp_max(.15)).clamp(0.,5.)
            score=missing+3.*(1.-a)+.4*obs.edge[start:end]
            score=score.masked_fill(~obs.valid[start:end]|occupied[start:end],-1.)
            largest,offset=score[:,ix].max(-1)
            take=ix[torch.arange(192,device=k.device),offset]
            which=take+19200*torch.arange(start,end,device=k.device)[:,None]
            selected.extend(which[largest>=.45].cpu().tolist())
        found=set(selected)
        tiles={j//19200*192+(j%19200//160//10)*16+j%160//10 for j in found}
        rows.append(dict(probe=key,writes=n,old=old,native=len(targets),eps2d=epsilon,
                         reference=len(found),same=len(found&targets),only_native=len(targets-found),
                         only_reference=len(found-targets),same_tiles=len(tiles&blocks),
                         other_location=len(tiles&blocks)-len(found&targets)))
    print(rows,flush=True)
    publish(OUT,key+"_proposals",rows)


if __name__=="__main__":
    assert __debug__
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.065)
    cv2.setNumThreads(1)
    evaluate(sys.argv[1])
