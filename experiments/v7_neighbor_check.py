"""Recount camera support and cross-check actual updates against matched inactive maps."""
import argparse
import json
import os
from pathlib import Path
from experiments.v7_results import PUBLIC,read,subset,COR,sha,verify_group
from experiments.v7_real_grid import ACTORS,ARMS,stage as sparse,SEEDS
from experiments.v7_virtual_check import table

SCENES=("1_room","1_desk",*COR)
MODES=("direct","prior")
BANKS=("sparse","all")


def inputs(d,root):
    raw=read(d/"all_neighbors.csv")
    assert len(raw)==20
    match={(r["scene"],r["mode"],r["bank"]):r for r in raw}
    if root:
        from experiments.v7_neighborhood import load,support,rows
        from experiments.v7_real_packets import load as initial
        import torch
        verify_group(root,"all_neighbors",10)
        assert raw==[{k:str(v)for k,v in q.items()}for q in rows()]
    for m in MODES:
        for s in SCENES:
            if root:
                a,x=initial(s,m)
                b,y=load(s,m)
                assert torch.equal(a["links"],b["links"])
                assert x["sensor"]==y["parent"]
                assert all(x[k]==y[k]for k in ("selected","writes","slots","first","second"))
                for data,label in ((a,"sparse"),(b,"all")):
                    assert all(int(match[s,m,label][k])==v for k,v in support(data).items())
                del a,b
            for t in BANKS:
                q=match[s,m,t]
                assert q["selected"]=="18"and q["writes"]==match[s,m,"sparse"]["writes"]
                n=int(q["samples"])
                assert n==110592 and 0<=int(q["trusted"])<=n
                assert 0<=int(q["far"])<=int(q["near"])<=int(q["pairs"])<=int(q["any"])<=n
                assert 0<=int(q["two"])<=min(int(q["back"]),int(q["usable"]))
        for k in BANKS:
            print(m,k,*[sum(int(match[s,m,k][a])for s in COR)for a in ("any","pairs","near","far","usable","back","two")])


def check(d,root,j):
    tag="neighbors_route_"+str(j)
    subset(d,root,tag,SCENES,MODES,len(ARMS))
    edits=read(d/f"{tag}_changes.csv")
    if root:
        from experiments.v7_neighbor_route import counts
        assert edits==[{k:str(v)for k,v in q.items()}for q in counts(j)]
    changes={(t["scene"],t["mode"],t["bank"],t["arm"]):t for t in edits}
    assert len(edits)==len(changes)==10*2*2*len(ACTORS)
    weights={}
    for name,k in (("observed_fit","L"),("interdependent","M")):
        for q in read(d/f"{name}_{j}_models.csv"):
            weights[k+"_"+q["kind"]]=q["weights"]
    weights["M_none"]=weights["M_joint"]
    for m in MODES:
        data={key:table(read(d/f"{name}_{m}.csv"))for key,name in zip(BANKS,(sparse(j),tag))}
        for s in SCENES:
            for a in ("compact","anchor","initial","upper"):
                assert data["sparse"][s,a]==data["all"][s,a]
            if root:
                from splatgain.v7_lock import opacity
                from splatgain.v7_barrier import replace_opacity
                import numpy as np
                path=root/tag/m/"maps"/s
                rec={v["arm"]:v for v in json.loads((path/"sealed.json").read_text())}
                packet=root/"all_neighbors"/m/s/"sensor.pt"
                assert tuple(rec)==ARMS and rec["initial"]["source"]==sha(packet)
                for key in ACTORS:
                    a,b,c=[(path/(key+"_"+q+".sgx")).read_bytes()for q in ("empty","full","safe")]
                    x,y,z=map(opacity,(a,b,c))
                    assert replace_opacity(a,y)==b and replace_opacity(a,z)==c
                    assert ((x==z)|(z==y)).all()
                    for q,value in (("full",y),("safe",z)):
                        v=rec[key+"_"+q]
                        assert v["model"]==weights[key]and v["source"]==rec["initial"]["source"]
                        assert int(np.count_nonzero(value<x))==int(v["less"])
                        assert int(np.count_nonzero(value>x))==int(v["more"])
                        assert int(v["selected"])==18
            for bank in BANKS:
                for key in ACTORS:
                    a,b=[changes[s,m,bank,key+"_"+q]for q in ("full","safe")]
                    for r in (a,b):
                        assert int(r["born"])<=int(r["raise_peak"])
                        assert int(r["identical"])==int(int(r["lower"])+int(r["raise_peak"])==0)
                        if r["identical"]=="1":
                            u=data[bank]
                            assert all(u[s,r["arm"]][q]==u[s,key+"_empty"][q]for q in ("sse","ok10","miss","close"))
                    assert all(int(a[q])>=int(b[q])for q in ("lower","raise_peak","born"))
        for name in ACTORS:
            for op in ("full","safe"):
                arm=name+"_"+op
                for bank in BANKS:
                    t=data[bank]
                    def delta(k,other):
                        return sum(int(t[s,arm][k])-int(t[s,other][k])for s in COR)
                    amounts=[sum(int(changes[s,m,bank,arm][k])for s in COR)for k in ("lower","raise_peak","born")]
                    print(m,arm,bank,*amounts,*[delta(k,base)for base in (name+"_empty","anchor")
                         for k in ("ok10","harmed","miss","close","new_front")])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    p.add_argument("--seed",type=int,choices=SEEDS)
    opt=p.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    d=root/"results"if root else PUBLIC
    inputs(d,root)
    if opt.seed:
        check(d,root,opt.seed)
