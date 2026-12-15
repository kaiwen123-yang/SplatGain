"""Stream unchanged 640x480 inputs, decimate only the inner integration grid."""
from dataclasses import replace
import argparse
from pathlib import Path

import numpy as np
from s1_hires_input import build, CLIPS, ROOT, SeedMap, torch


def sample(frame, stride, offset):
    x,y = offset
    if stride<1 or min(x,y)<0 or max(x,y)>=stride:
        raise ValueError("invalid pixel phase")
    K = frame.K.copy()
    K[:2,2] -= [x,y]
    K[:2] /= stride
    return replace(frame,K=K,rgb=np.ascontiguousarray(frame.rgb[y::stride,x::stride]),
                   depth=np.ascontiguousarray(frame.depth[y::stride,x::stride]))


class Lattice(SeedMap):
    """Fixed or four-phase integration. Projective fusion otherwise stays unchanged."""
    def __init__(self, stride, quota, cycle):
        super().__init__(max_additions=quota)
        self.stride = stride
        self.cycle = cycle

    def update(self,frame):
        x = (self.stride-1)//2
        offset = (x,x)
        if self.cycle:
            # Diagonal and horizontal movement over a 2x2 pattern of sampling phases.
            offset = ((1,1),(3,3),(1,3),(3,1))[self.frames%4]
        event = super().update(sample(frame,self.stride,offset))
        event.update(offset=list(offset),stride=self.stride)
        return event


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT/"work")
    p.add_argument("--receipts",type=Path,required=True)
    p.add_argument("--folder",type=Path,required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    args.folder.mkdir(parents=True,exist_ok=False)
    for tag,params in (("fixed48",(4,48,False)),("fixed768",(4,768,False)),
                       ("cycle768",(4,768,True)),("fixed3072",(4,3072,False))):
        dest = args.folder/tag
        dest.mkdir()
        for name in CLIPS:
            build(args.root,args.receipts,dest,name,mapper=Lattice(*params))
