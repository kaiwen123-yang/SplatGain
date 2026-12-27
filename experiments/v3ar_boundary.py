"""Reproduce the two early range-boundary counterexamples on the original sealed field."""
import cv2
import numpy as np
import torch

from experiments.v3ar_rebuild import (Video, REAL, WORK, OUT, scope, read, publish, digest, unpack)
from experiments.eth_maps import planes, draw, track
from experiments.v3af_reference import context, counts
from splatgain.v3z_edges import valid


@torch.inference_mode()
def check():
    folder = WORK/"full"
    source = folder/"before/field.sg16"
    r, = [q for q in read(folder/"fields.csv") if q["arm"]=="before"]
    assert r["map_id"] == digest(source)
    g = planes(torch.from_numpy(unpack(source.read_bytes())).cuda())
    rows = []
    with scope():
        v = Video(REAL)
        try:
            ref = v.truth()
            poses,_ = track(v,"sensor")
            origin = next(i for i in poses if i in ref)
            base = poses[origin]@np.linalg.inv(ref[origin])
            for i in (1612,1628):
                assert i in v.queries
                _,z = v.read(i,held=True)
                gt = z.astype(float)/5000.
                _,pred = draw(g,base@ref[i],v.K,z.shape)
                ctx = context(gt)
                output = counts(gt,pred,ctx,relaxed=False)
                for radius,t in ctx[1].items():
                    a,b = gt.ravel()[t.pivots],pred.ravel()[t.pivots].astype(float)
                    ok = (abs(a-b)<=.1)&(b>0.)
                    edge = ok&~valid(b)
                    legacy,strict = int(ok.sum()),int((ok&~edge).sum())
                    assert legacy==output[f"r{radius}_ok10"] and strict==output[f"r{radius}_center"]
                    assert edge.sum()==output[f"r{radius}_center_outside"] and edge.any()
                    rows.append(dict(index=i,radius=radius,total=len(a),positive=legacy,in_range=strict,
                                     excluded=int(edge.sum()),ref_min=float(a[edge].min()),ref_max=float(a[edge].max()),
                                     min_depth=float(b[edge].min()),max_depth=float(b[edge].max())))
        finally:
            v.close()
    publish(OUT,"boundary",rows)
    print(rows)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    check()
