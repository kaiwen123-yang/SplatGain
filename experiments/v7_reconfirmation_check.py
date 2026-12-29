"""Audit fixed-base intervention budgets, histograms and both observations."""
from pathlib import Path
import os
import json
import argparse
from experiments.v7_partition_check import PROBES
from experiments.v7_compare import assay,SCENES
from experiments.v7_results import PUBLIC,COR,read,subset

METHODS=("raw","reference","all","pooled","mean","joint","uniform","shuffled","tight","coverage",
         "either","stable","photometric","foreground","no_front","utility","lower","optical")
ORIGINS=dict(gate=("decision","joint_11"),half=("decision","half"),prior=("products","protected"))
ARMS=tuple(n+"_"+k for n in ORIGINS for k in METHODS)


def verify(d,root):
    subset(d,root,"reconfirm",PROBES,("direct","prior"),len(ARMS))
    assay(d,"reconfirm",root)
    for m in ("direct","prior"):
        source={p:{(r["scene"],r["arm"]):r for r in read(d/f"{p}_{m}.csv")}for p in ("decision","products")}
        lines=read(d/f"reconfirm_{m}_maps.csv")
        scores={(q["scene"],q["arm"]):q for q in read(d/f"reconfirm_{m}.csv")}
        for s in PROBES:
            fields=[r for r in lines if r["scene"]==s]
            if root:
                import numpy as np
                from experiments.v7_reconfirmation import candidate
                from splatgain.v7_barrier import replace_opacity
                from splatgain.v7_lock import opacity
                folder=root/"reconfirm"/m/"maps"/s
                fields=json.loads((folder/"sealed.json").read_text())
                _,h,group=candidate(s,m)
            lookup={r["arm"]:r for r in fields}
            if fields:
                assert [r["arm"]for r in fields]==list(ARMS)
            for k,(p,b)in ORIGINS.items():
                assert all(source[p][s,b][key]==scores[s,k+"_raw"][key]for key in
                     ("ok10","ok2","sse","miss","harmed","obj3_hit","obj7_hit"))
                if not fields:
                    continue
                a={v:lookup[k+"_"+v]for v in METHODS}
                assert a["raw"]["field"]==a["raw"]["baseline"]
                assert a["joint"]["visible"]==a["shuffled"]["visible"]
                assert a["joint"]["strength"]==a["shuffled"]["strength"]
                assert int(a["tight"]["visible"])<=int(a["joint"]["visible"])<=int(a["either"]["visible"])
                if root:
                    ref=(folder/(k+"_reference.sgx")).read_bytes()
                    n=int(a["raw"]["points"])
                    origin=opacity(ref)
                    assert not origin[n:].any()
                    saved={}
                    for r in METHODS[1:]:
                        path=folder/(k+"_"+r+".sgx")
                        content=path.read_bytes()
                        values=opacity(content)
                        assert a[r]["candidate"]==h
                        assert np.array_equal(origin[:n],values[:n])
                        assert replace_opacity(ref,values)==content
                        assert int(a[r]["strength"])==int(values[n:].sum())
                        assert int(a[r]["visible"])==int(np.count_nonzero(values[n:]))
                        if r in ("joint","shuffled"):
                            saved[r]=values[n:]
                    for u in (1,2,3,4):
                        assert np.array_equal(*[np.bincount(v[group==u],minlength=256)for v in saved.values()])
        for arm in ARMS:
            def diff(k):
                return sum(int(scores[s,arm][k])-int(scores[s,"compact"][k])for s in COR)
            print(m,arm,*[diff(k)for k in ("ok10","harmed","miss","close","new_front")],
                  *[sum(int(scores[s,arm][k])for s in SCENES)for k in ("obj3_hit","obj7_hit")])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    opt=p.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    verify(root/"results" if root else PUBLIC,root)
