"""A new SG16 viewer must reproduce every evaluated pixel of the reference GPU reader."""
from pathlib import Path
import os
import torch
import numpy as np
from experiments.v3y_eval import MAIN,PUB,DEV
from experiments.v3x_compare import DOMAIN,PATH,digest,read,publish
from experiments.v3w_quality import planes, query_list, render
from splatgain.v3x_view import unpack, render as standalone


@torch.inference_mode()
def run():
    os.chdir(DOMAIN["smooth"])
    rows = []
    for scene in DEV:
        for arm in ("direct","attention_11","feedback"):
            d = MAIN/scene/"attention_11" if arm=="feedback" else PATH/scene/arm
            h, = read(d/"seal.csv")
            src = d/"field.sg16"
            assert digest(src)==h["sha"]
            g = unpack(src.read_bytes())
            field = planes(torch.from_numpy(g).cuda())
            checked,hits = 0,0
            for i,q in query_list(scene):
                if q.pose is None:
                    continue
                ref,z = render(field,q)
                rgb,depth,a = standalone(g,q.pose,q.K)
                assert np.array_equal(ref,rgb) and np.array_equal(z,depth)
                assert np.array_equal(a>=.5,depth>0.)
                checked += 1
                hits += int((depth>0.).sum())
            rows.append(dict(scene=scene,arm=arm,sha=h["sha"],views=checked,hit=hits,
                             pixels=checked*640*480,rgb_max=0,depth_max_m=0))
    assert len(rows)==12 and sum(r["views"] for r in rows)==243
    publish(PUB,"reader",rows)
    print("bitwise verified",len(rows),sum(r["pixels"] for r in rows))


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.06)
    run()
