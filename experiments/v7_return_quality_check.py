"""Audit equal camera selection, unchanged donors, exact geometry transitions and appearance."""
import os
import argparse
from pathlib import Path
from statistics import mean
from experiments.v7_results import PUBLIC,subset,read,COR
from experiments.v7_virtual_check import table

STAGE="return_quality"
START={"joint":"M_joint_safe","pooled":"M_pooled_safe","outer":"L_outer_safe","inactive":"M_joint_empty"}
SCENES=("1_room","1_desk",*COR)
ARMS=("anchor","initial","joint_empty","joint_open","joint_tight","joint_fitted","joint_finish",
      *(k+"_"+m for k in ("pooled","outer","inactive")for m in ("empty","finish")))


def check(d,root):
    subset(d,root,STAGE,SCENES,("direct","prior"),len(ARMS))
    counts=read(d/f"{STAGE}_counts.csv")
    assert len(counts)==len(ARMS)*10
    if root:
        import json
        from experiments.v7_return_quality import rows,readout
        from splatgain.v5_wire import TYPE
        import numpy as np
        assert counts==[{k:str(v)for k,v in r.items()}for r in rows()]
    for m in ("direct","prior"):
        size=table([v for v in counts if v["mode"]==m])
        result=table(read(d/f"{STAGE}_{m}.csv"))
        ref=table(read(d/f"neighbors_route_11_{m}.csv"))
        for s in SCENES:
            for name in ("anchor","initial"):
                assert all(result[s,name][a]==ref[s,name][a]for a in ("ok10","ok2","sse","miss","close"))
            if root:
                folder=root/STAGE/m/"maps"/s
                records=json.loads((folder/"sealed.json").read_text())
                assert [r["arm"]for r in records]==list(ARMS)
                def data(a):
                    return (folder/(a+".sgx")).read_bytes()
                first,second=data("joint_fitted"),data("joint_finish")
                assert first[:40]==second[:40]
                a,b=[np.frombuffer(blob,TYPE,count=(len(blob)-72)//20,offset=40)for blob in (first,second)]
                assert all((a[k]==b[k]).all()for k in ("p","q"))and (a["rgba"][:,1:]==b["rgba"][:,1:]).all()
            for actor,donor in START.items():
                base=actor+"_empty"
                if root:
                    assert data(base)==readout(s,m,donor)
                assert all(result[s,base][a]==ref[s,donor][a]for a in ("ok10","ok2","sse","miss","close"))
                for name in (a for a in ARMS if a.startswith(actor+"_")):
                    q=size[s,name]
                    assert int(q["selected"])==18<int(q["writes"])
                    assert int(q["points"])==int(size[s,base]["points"])+int(q["new"])
                    x=result[s,name]
                    for code,key in (("self",base),("anchor","anchor")):
                        y=result[s,key]
                        for k,up,down in (("ok10","fix","harm"),("miss","miss","fill"),("close","near","clear")):
                            assert int(x[k])-int(y[k])==int(x[code+"_"+up])-int(x[code+"_"+down])
        for a in ARMS:
            if a in ("anchor","initial"):
                continue
            origin=a.split("_")[0]+"_empty"
            for group,scenes in (("revisit",COR),("control",SCENES[:2])):
                def sm(k,ref=a):
                    return sum(int(result[s,ref][k])for s in scenes)
                def avg(k):
                    return mean(float(result[s,a][k])for s in scenes)
                print(m,group,a,*[sm(k)-sm(k,origin)for k in ("ok10","ok2","miss","close")],
                      *[sm(k)for k in ("self_fix","self_harm","self_near","anchor_fix","anchor_harm")],
                      *[round(avg(k),6)for k in ("ok10_pct","ok2_pct","miss_pct","close_pct","psnr","ssim","lpips")])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--live",action="store_true")
    opt=cli.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    check(root/"results"if root else PUBLIC,root)
