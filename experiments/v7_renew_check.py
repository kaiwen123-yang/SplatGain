"""Compare every retained atom identity and every exposure packet with the sealed original."""
import os
import json
from pathlib import Path
import argparse
from experiments.v7_partition_check import PROBES
from experiments.v7_compare import assay,SCENES
from experiments.v7_results import PUBLIC,read,subset,verify_group,sha,COR

ARMS=("original","target","raw","global","uniform","permuted","combined","split","cautious","full","clear","stationary",
       "newonly","oldonly","only_fill","points","measured","minimum","posterior","posterior_care","posterior_full",
       "keep_peak","keep_size","keep_xyz","auxiliary","active")


def views(d,root):
    source={(t["scene"],t["mode"]):t for t in read(d/"route.csv")}
    data=read(d/"transfer_evidence.csv")
    rows={(t["scene"],t["mode"]):t for t in data}
    assert len(rows)==len(source)==len(data)==32 and set(rows)==set(source)
    if root:
        verify_group(root,"transfer_evidence",38)
    for key,t in rows.items():
        orig=source[key]
        assert t["views"]==orig["writes"]and t["windows"]==orig["windows"]and t["input"]==orig["packet"]
        assert 0<=int(t["pair"])<=int(t["tokens"])==256*int(t["views"])*int(t["windows"])
        if root:
            place=root/"transfer_evidence"/t["mode"]/t["scene"]
            assert sha(place/"rgb.pt")==t["image"]and sha(place/"votes.pt")==t["occupancy"]
            assert t=={k:str(x)for k,x in json.loads((place/"seal.json").read_text()).items()}
    print("paired appearance",len(rows),"public packets",sum(int(r["tokens"])for r in data),"rays")


def verify(d,root):
    subset(d,root,"renew",PROBES,("direct","prior"),len(ARMS))
    assay(d,"renew",root)
    for m in ("direct","prior"):
        lines=read(d/f"renew_{m}_maps.csv")
        scores={(t["scene"],t["arm"]):t for t in read(d/f"renew_{m}.csv")}
        previous={(t["scene"],t["arm"]):t for t in read(d/f"route_eval_{m}.csv")}
        for s in PROBES:
            for a,b in (("original","protected"),("target","joint_11")):
                assert all(scores[s,a][key]==previous[s,b][key]for key in
                    ("sse","miss","ok10","ok2","harmed","obj3_hit","obj7_hit"))
            if root:
                rows=json.loads((root/"renew"/m/"maps"/s/"sealed.json").read_text())
            else:
                rows=[r for r in lines if r["scene"]==s]
            if not rows:
                continue
            assert [r["arm"]for r in rows]==list(ARMS)
            idx={r["arm"]:r for r in rows}
            for r in rows:
                assert r["base"]==idx["original"]["field"]and r["proposal"]==idx["target"]["field"]
                assert int(r["points"])==int(r["original"])+(0 if r["arm"]=="original"else int(r["added"]))
                assert all(0.<=float(r[k])<=1. for k in ("mean_old","mean_add"))
            for a in ("uniform","permuted"):
                for key in ("mean_old","mean_add"):
                    assert abs(float(idx[a][key])-float(idx["split"][key]))<5.e-6
        for a in ARMS:
            def diff(key):
                return sum(int(scores[s,a][key])-int(scores[s,"compact"][key])for s in COR)
            print(m,a,*[diff(k)for k in ("ok10","harmed","miss","close")],
                  *[sum(int(scores[s,a][k])for s in SCENES)for k in ("obj3_hit","obj7_hit")])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    p.add_argument("--views",action="store_true")
    o=p.parse_args()
    root=Path(os.environ["SG_RUN"])if o.live else None
    (views if o.views else verify)(root/"results" if root else PUBLIC,root)
