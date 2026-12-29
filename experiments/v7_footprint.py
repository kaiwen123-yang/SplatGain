"""Re-read sealed footprint controls at the original positions. Evaluation only."""
import json
import sys
import os
import numpy as np
import torch
from experiments.v7_map import setup,emit,sha,ROOT,run,read
from experiments.v7_trace import valid,frames,TOTAL,SCENES
from experiments.v7_lineage import encode
from experiments.v7_footprint_check import DESIGN,STAGE,verify_group
from splatgain.v5_wire import decode


def band(pred,ref):
    ok=valid(pred).all(1)
    gap=np.minimum(pred[:,0],pred[:,2])-pred[:,1]
    error=np.abs(pred-ref).max(1)
    tests=[ok&(error<=limit)&(gap>.1000001)for limit in (.02,.05,.10,.12)]
    tests.append(ok&(error<=.10)&(gap>.1500001))
    return np.stack(tests,1)@np.array([1,2,4,8,16])


@torch.inference_mode()
def examine(s):
    from experiments.eth_maps import planes,draw
    setup()
    torch.cuda.set_per_process_memory_fraction(.07)
    fields={}
    for kind,methods in DESIGN.items():
        folder=ROOT/kind/"direct/maps"/s
        rec={t["arm"]:t for t in json.loads((folder/"sealed.json").read_text())}
        for items in methods.values():
            for k in items:
                p=folder/(k+".sgx")
                assert sha(p)==rec[k]["field"]
                fields[k]=planes(torch.from_numpy(decode(p.read_bytes())).cuda())
    rows={r:[]for r in TOTAL}
    for j,camera,*_ in frames(s):
        active={}
        for r in TOTAL:
            path=ROOT/f"trace/{s}/{j}_{r}.npz"
            if path.exists():
                with np.load(path)as raw:
                    ix=raw["ix"]
                    batch=[dict(scene=s,view=j,ordinal=t+1,radius=r)for t in range(len(ix))]
                    active[r]=ix,raw["ref"],batch
        if not active:
            continue
        for k,v in fields.items():
            _,z=draw(v,camera.pose,camera.K,camera.depth.shape)
            for r,(ix,ref,batch)in active.items():
                pred=z.ravel()[ix].astype("d")
                for t,c,b in zip(batch,encode(pred,ref),band(pred,ref),strict=True):
                    t[k]=int(c)
                    t[k+"_band"]=int(b)
        for r,v in active.items():
            rows[r].extend(v[2])
    for r,lst in rows.items():
        emit.save(f"{STAGE}_{r}_{s}",lst)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        s=sys.argv[1]
        assert s in SCENES
        examine(s)
    else:
        verify_group(ROOT,"lineage",4)
        for key in DESIGN:
            verify_group(ROOT,"assay_"+key,4)
        run(STAGE,{s:(set(),"v7_footprint",[s],[f"results/{STAGE}_{r}_{s}.csv"for r in TOTAL])for s in SCENES},2)
        for r,n in TOTAL.items():
            values=[q for s in SCENES for q in read(ROOT/f"results/{STAGE}_{r}_{s}.csv")]
            assert len(values)==n
            emit.save(f"{STAGE}_{r}",values)
