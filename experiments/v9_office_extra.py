"""Full-width secondary office study. Construct every option using only the fixed writes."""
from hashlib import sha256
import json
import os
import sys

import numpy as np
import torch

from experiments.v4_queue import ROOT,atomic,run,sha
from experiments.v4_controls import save
from experiments.v4_sources import read
from experiments.v8_store import gpu,init
from experiments.v8_radiance import layers
from experiments.v9_office_build import sources,tag,ARMS as OLD,ARTIFACTS,OFFICE,SPLITS
from experiments.v9_options import features
from experiments.v9_partition_maps import selected,decisions,generate,ARMS
from splatgain.v8_context import split

FULL=tuple(v for v in SPLITS if v[2]==640)
SUPPLEMENT=OFFICE/"alternatives"


def anchors(label):
    folder=ARTIFACTS/label
    signed=json.loads((folder/"record.json").read_text())
    assert set(signed["items"])==set(OLD)
    data={}
    for k in OLD:
        path=folder/(k+".bin")
        info=signed["items"][k]
        assert info["bytes"]==path.stat().st_size and sha(path)==info["field"]
        data[k]=path.read_bytes()
    return data,signed


@torch.inference_mode()
def extra(j,m,w,publish=True,models=None):
    assert (j,m,w)in FULL
    init()
    label=tag(j,m,w)
    t,c,z,k,identity=sources(j,m,w)
    items,document=anchors(label)
    assert identity==document["stream"]
    stream=(gpu(t),k,gpu(z.astype("f")*.0002),gpu(c,torch.uint8),gpu(np.arange(len(t))%2,torch.long))
    base,_=split(items["mass"],"cuda")
    pair=tuple(q for q,v in layers(base))
    buf=features(pair,stream)
    folder=SUPPLEMENT/label
    if publish:
        assert models is None
        folder.mkdir(exist_ok=False,parents=True)
    entries={}
    rows=[]
    dedup={}
    for a,answer in decisions(buf,generate()if models is None else models):
        encoded,record=selected(buf,answer)
        signature=sha256(encoded).hexdigest()
        if publish:
            target=folder/(a+".bin")
            if signature in dedup:
                os.link(dedup[signature],target)
            else:
                with target.open("xb")as f:
                    f.write(encoded)
                dedup[signature]=target
            assert target.read_bytes()==encoded
        entries[a]=dict(field=signature,size=len(encoded))
        rows.append(dict(scene=label,arm=a,base_bytes=len(items["mass"]),**record))
    if publish:
        assert set(entries)==set(ARMS)
        atomic(folder/"record.json",dict(base=document["items"]["mass"]["field"],items=entries))
        save("v9_office_extra_"+label,rows)
    print(label,len(rows),len(buf["valid"]),flush=True)
    return rows


def reopen(label,base):
    folder=SUPPLEMENT/label
    item=json.loads((folder/"record.json").read_text())
    assert item["base"]==sha256(base).hexdigest()and set(item["items"])==set(ARMS)
    out={}
    for name in ARMS:
        f=folder/(name+".bin")
        q=item["items"][name]
        assert f.stat().st_size==q["size"]and sha(f)==q["field"]
        out[name]=f.read_bytes()
    return out


def queue():
    for key in ("v9_office_build","v9_partition_train","v9_partition_export"):
        assert (ROOT/f"receipts/{key}.exit").read_text().strip()=="0"
    assert not (OFFICE/"opening.json").exists()
    jobs={}
    for j,m,w in FULL:
        label=tag(j,m,w)
        paths=[f"v9/office/alternatives/{label}/{k}.bin"for k in ARMS]+[
               f"v9/office/alternatives/{label}/record.json",f"results/v9_office_extra_{label}.csv"]
        jobs[label]=(set(),"v9_office_extra",[j,m],paths)
    run("v9_office_extra",jobs,2)
    save("v9_office_extra",[v for args in FULL for v in read(ROOT/f"results/v9_office_extra_{tag(*args)}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)==1:
        queue()
    else:
        _,j,m=sys.argv
        assert not (OFFICE/"opening.json").exists()
        extra(j,m,640)
