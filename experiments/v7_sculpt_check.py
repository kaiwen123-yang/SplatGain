"""Read back and compare every shape, displacement and opacity control at like-for-like inputs."""
import argparse
import os
import json
from pathlib import Path
from statistics import mean
from experiments.v7_results import PUBLIC,read,sha,verify_group
from experiments.v7_compare import SCENES
from experiments.v7_protocol import PLACE
from experiments.v7_virtual_check import table
from experiments.v7_inner_check import validate_scores
from experiments.v7_sculpt_grid import ARMS,BASES,STAGE


def check(d,root):
    edits=table(read(d/f"{STAGE}_edits.csv"))
    assert len(edits)==8*(len(ARMS)-4)
    fixed=table(read(d/f"assay_{STAGE}.csv"))
    assert len(fixed)==4*(len(ARMS)+4)
    net,=[r["weights"]for r in read(d/"interdependent_11_models.csv")if r["kind"]=="joint"]
    if root:
        from splatgain.v5_wire import decode
        import numpy as np
        verify_group(root,STAGE,16)
        verify_group(root,"assay_"+STAGE,4)
        assert edits==table([v for s in (*SCENES,*PLACE)for v in read(d/f"{STAGE}_edits_{s}.csv")])
    for mode,group in (("direct",SCENES),("inner",PLACE)):
        fields=table(read(d/f"{STAGE}_{mode}_maps.csv"))
        raw=read(d/f"{STAGE}_{mode}.csv")
        scores=validate_scores(raw,group,ARMS)if mode=="inner"else table(raw)
        previous=table(read(d/f"moment_field_{mode}.csv"))
        maps=table(read(d/f"moment_field_{mode}_maps.csv"))
        assert len(fields)==len(ARMS)*4 and len(scores)==4*(len(ARMS)+int(mode=="direct"))
        for s in group:
            if root:
                folder=root/STAGE/mode/"maps"/s
                logs=json.loads((folder/"sealed.json").read_text())
                assert [q["arm"]for q in logs]==list(ARMS)
                assert [fields[s,k]for k in ARMS]==[{k:str(v)for k,v in r.items()}for r in logs]
                assert all(sha(folder/(v["arm"]+".sgx"))==v["field"]for v in logs)
                origin={t:decode((folder/(t+".sgx")).read_bytes())for t in BASES}
                p=root/STAGE/f"direct/results/panel_{s}.csv"if mode=="direct"else d/f"{STAGE}_inner_{s}.csv"
                assert [t for t in raw if t["scene"]==s]==read(p)
                if mode=="direct":
                    assert [t for (n,k),t in fixed.items()if n==s]==[dict(mode=mode,**t)for t in read(d/f"assay_{STAGE}_direct_{s}.csv")]
            for a in ARMS:
                q=scores[s,a]
                assert q["valid"]==previous[s,"protected"]["valid"]
                assert int(q["gained"])-int(q["harmed"])==int(q["net"])
                f=fields[s,a]
                if a in ARMS[:4]:
                    assert maps[s,a]["field"]==f["field"]
                    assert all(q[k]==previous[s,a][k]for k in ("sse","ok2","ok10","miss","close","obj3_hit","obj7_hit"))
                    continue
                t=edits[s,a]
                base,branch=a.split("_",1)
                assert base==t["source"]and base in BASES
                assert f["points"]==fields[s,base]["points"]==t["points"]
                assert f["field"]==t["sha"]
                assert t["model"]==(net if branch.startswith("observed")else "none")
                assert int(t["lower"])+int(t["raise_peak"])<=int(t["changed"])<=int(t["points"])
                if branch in ("peak","peak8","centre"):
                    assert int(t["shape"])==0
                if branch in ("centre","shape","geometry","geometry8"):
                    assert int(t["lower"])==int(t["raise_peak"])==0
                if root:
                    b=origin[base]
                    y=decode((folder/(a+".sgx")).read_bytes())
                    assert np.array_equal(b[:,11:],y[:,11:])
                    assert np.isfinite(y).all()and np.all(y[:,7:10]>0)
                    count=np.any(y[:,:3]!=b[:,:3],1)|np.any(y[:,7:10]!=b[:,7:10],1)|(y[:,10]!=b[:,10])
                    assert int(t["changed"])==int(count.sum())
        for a in ARMS:
            def total(k):
                return sum(int(scores[s,a][k])for s in group)
            def avg(k):
                return round(mean(float(scores[s,a][k])for s in group),5)
            hits=[]
            if mode=="direct":
                for r,n in ((3,1214),(7,5870)):
                    assert sum(int(fixed[s,a][f"r{r}_n"])for s in group)==n
                hits=[sum(int(fixed[s,a][k])for s in group)for k in ("r3_shape","r7_shape","r3_center","r3_blocked")]
            print(mode,a,total("obj3_hit"),total("obj7_hit"),*hits,*[avg(k)for k in
                  ("ok10_pct","ok2_pct","miss_pct","close_pct","psnr","ssim","lpips")])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    opt=p.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    check(root/"results"if root else PUBLIC,root)
