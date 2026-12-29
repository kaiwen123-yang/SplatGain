"""Compare like-for-like native inputs, including a no-intervention and a no-network attenuation."""
import argparse
import os
import json
from pathlib import Path
from statistics import mean
from experiments.v7_results import PUBLIC,read,sha,TUM,verify_group
from experiments.v7_virtual_check import table

GROUP="native_support"
ACTORS=("joint6","pooled6","outer6")
PLANS=("empty","full","stable","strict","sparse","soft","prior","trimmed","extra","only_old","only_new","colour")
ARMS=tuple(a+"__"+k for a in ACTORS for k in PLANS)
KEYS=("ok10_pct","ok2_pct","miss_pct","close_pct","psnr","ssim","lpips")


def audit(d,root):
    jobs=table(read(d/(GROUP+".csv")))
    scores=table(read(d/(GROUP+"_score.csv")))
    source=table(read(d/"k_system.csv"))
    baseline=table(read(d/"k_system_scores.csv"))
    assert len(jobs)==len(scores)==len(ARMS)*4
    if root:
        import numpy as np
        from splatgain.v3x_compact import unpack,DTYPE
        verify_group(root,GROUP,8)
    for s in TUM:
        if root:
            folder=root/GROUP/s
            records=json.loads((folder/"sealed.json").read_text())
            assert [jobs[s,k]for k in ARMS]==[{k:str(v)for k,v in t.items()}for t in records]
            assert [scores[s,k]for k in ARMS]==read(d/f"{GROUP}_score_{s}.csv")
        for actor in ACTORS:
            prior=source[s,actor]
            full=baseline[s,actor]
            if root:
                f=(folder/(actor+"__full.sg16")).read_bytes()
                first=np.frombuffer(f,DTYPE,offset=40,count=int(prior["final"]))
            for k in PLANS:
                key=actor+"__"+k
                r=jobs[s,key];q=scores[s,key]
                assert r["provider"]==actor and r["plan"]==k and r["field"]==q["field"]
                assert r["parent"]==prior["map_id"]and r["seed"]==prior["initial"]
                assert r["points"]==q["points"]==prior["final"]and float(r["count_seconds"])>0.
                assert all(r[v]==prior[v]for v in ("camera","sensor","writes"))
                assert all(q[v]==full[v]for v in ("queries","views","valid"))
                if k=="full":
                    assert r["field"]==r["parent"]and all(q[v]==full[v]for v in ("ok10_pct","miss_pct","close_pct","psnr"))
                if k in ("empty","prior","only_old"):
                    assert r["born"]=="0"
                if k in ("empty","only_new"):
                    assert r["raised"]==r["reduced"]=="0"
                if k=="colour":
                    assert all(q[t]==scores[s,actor+"__trimmed"][t]for t in KEYS[:4])
                if root:
                    file=folder/(key+".sg16")
                    assert sha(file)==q["field"]
                    x=file.read_bytes()
                    assert len(unpack(x))==len(first)and x[:40]==f[:40]
                    arr=np.frombuffer(x,DTYPE,offset=40,count=len(first))
                    assert all(np.array_equal(arr[u],first[u])for u in ("p","n","s"))
                    if k!="colour":
                        assert np.array_equal(arr["rgb"],first["rgb"])
    for key in ARMS:
        print(key,*[sum(int(jobs[s,key][v])for s in TUM)for v in ("reduced","raised","born")],
              *[round(mean(float(scores[s,key][v])for s in TUM),6)for v in KEYS])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--live",action="store_true")
    opt=cli.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    audit(root/"results"if root else PUBLIC,root)
