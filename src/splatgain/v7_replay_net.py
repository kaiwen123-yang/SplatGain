"""CUDA graph replay of a fixed 18-camera block. No cached camera or output values."""
from contextlib import contextmanager
from unittest.mock import patch
import torch
from . import v7_cavity,v7_ownership,v7_competition,v7_restoration,v7_graph,v7_subsets
from .v7_static import remap,exchange,compress,conditional,masks
from .v7_route import batches

REQUIRED=("features","views","image","motion","match","id","J","L","A","B","obs","before",
          "available","known","resid","legal","depth","ed","proposal","evidence_rgb","J_rgb","A_rgb",
          "B_rgb","res_rgb","old_rgb","stereo","mutual")


@contextmanager
def fixed():
    with patch.object(v7_cavity,"compress",compress),patch.object(v7_ownership,"exchange",exchange),\
         patch.object(v7_competition,"exchange",exchange),patch.object(v7_restoration,"exchange",exchange),\
         patch.object(v7_graph,"conditional",conditional),patch.object(v7_competition,"conditional",conditional),\
         patch.object(v7_subsets,"masks",masks):
        yield


def view(packet,i,sl):
    fields=REQUIRED if "evidence_rgb"in packet else REQUIRED[:16]
    return {k:(packet[k][sl]if k=="motion"else packet[k][i,sl])for k in fields}


def run(net,values):
    b={k:t.float()if t.dtype==torch.float16 else t for k,t in values.items()}
    _,b["id"]=remap(b["id"])
    b["g"]=b["features"].new_empty(b["id"].numel(),0)
    with torch.autocast("cuda",dtype=torch.bfloat16):
        data=net(b)
    optical=torch.stack([data[k].sigmoid()for k in ("open","support","birth","opacity")],-1)
    blocks=[data["prob"],optical,data["utility"],data["uv"]]
    if "confidence"in data:
        blocks.append(data["confidence"].sigmoid())
    if "restoration"in data:
        blocks.extend([data["restoration"].softmax(-1),data["shift"],data["effect"],
                    data["membership"].sigmoid()[...,None],data["weight"].sigmoid()[...,None],data["delta"]])
    return torch.cat(blocks,-1).half(),data["x"].float()


class Replay:
    @torch.inference_mode()
    def __init__(self,net,packet,*,capture=True):
        if net.training:
            raise ValueError("inference only")
        self.net=net
        device=next(net.parameters()).device
        n=min(18,packet["id"].size(1))
        shape=view(packet,0,slice(0,n))
        self.stage={k:v.contiguous().to(device,copy=True)for k,v in shape.items()}
        self.graph=None
        if capture:
            stream=torch.cuda.Stream(device=device)
            active=torch.cuda.current_stream(device)
            stream.wait_stream(active)
            with torch.cuda.stream(stream),fixed():
                for _ in range(3):
                    run(net,self.stage)
                stream.synchronize()
                self.graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph,stream=stream):
                    self.output=run(net,self.stage)
            active.wait_stream(stream)

    @torch.inference_mode()
    def __call__(self,packet,tiles=None):
        count=packet["id"].size(1)
        n=packet["id"].size(0)if tiles is None else min(packet["id"].size(0),tiles)
        if min(count,18)!=self.stage["id"].size(0)or n<1:
            raise ValueError("incompatible block shape")
        device=self.stage["id"].device
        readings=[]
        poses=[]
        with fixed():
            for j in range(n):
                values=[]
                motions=[]
                for sl,retain in batches(count):
                    x=view(packet,j,sl)
                    if self.graph is None:
                        flat,pose=run(self.net,{k:t.to(device)for k,t in x.items()})
                    else:
                        if x.keys()!=self.stage.keys():
                            raise ValueError("wrong input family")
                        for key,t in x.items():
                            dest=self.stage[key]
                            if t.shape!=dest.shape or t.dtype!=dest.dtype or t.device!=dest.device:
                                raise ValueError("incompatible input tensor "+key)
                            dest.copy_(t)
                        self.graph.replay()
                        flat,pose=self.output
                    # Snapshot before replaying the next independent camera block.
                    values.append(flat[retain].clone())
                    motions.append(pose[retain].clone())
                readings.append(torch.cat(values))
                poses.append(torch.cat(motions))
        combined=torch.cat(readings,1)
        def original(k):
            return packet[k][:n].transpose(0,1).flatten(1,2).contiguous().to(device)
        out=dict(px=original("px"),old=original("id"),match=original("match"),pose=torch.stack(poses),
                 stats=combined[...,:13].contiguous())
        if combined.size(-1)>=17:
            out.update(confidence=combined[...,13:17].contiguous(),stereo=original("stereo"))
        elif "stereo"in packet:
            out["stereo"]=original("stereo")
        if combined.size(-1)==32:
            out.update(restore=combined[...,17:21].contiguous(),shift=combined[...,21:24].contiguous(),
                effect=combined[...,24:27].contiguous(),member=combined[...,27].contiguous(),
                reward=combined[...,28].contiguous(),delta=combined[...,29:32].contiguous())
        return out
