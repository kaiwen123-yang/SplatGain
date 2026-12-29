"""Verify real field cardinalities, source identity and the reconstruction/readout tradeoff."""
import argparse
import os
import json
from pathlib import Path
from statistics import mean
from experiments.v7_virtual_check import table
from experiments.v7_inner_check import validate_scores
from experiments.v7_results import read,sha,verify_group,PUBLIC
from experiments.v7_compare import SCENES
from experiments.v7_protocol import PLACE
from experiments.v7_moment_grid import STAGE,ARMS,SOURCES,GATES,ACTIONS


def check(d,root):
    data=table(read(d/f"{STAGE}_edits.csv"))
    shape=table(read(d/f"assay_{STAGE}.csv"))
    assert len(data)==8*(len(ARMS)-1)and len(shape)==4*(len(ARMS)+4)
    if root:
        verify_group(root,STAGE,16)
        verify_group(root,"assay_"+STAGE,4)
        assert data==table([r for s in (*SCENES,*PLACE)for r in read(d/f"{STAGE}_edits_{s}.csv")])
    for mode,scenes in (("direct",SCENES),("inner",PLACE)):
        fields=table(read(d/f"{STAGE}_{mode}_maps.csv"))
        raw=read(d/f"{STAGE}_{mode}.csv")
        index=validate_scores(raw,scenes,ARMS)if mode=="inner"else table(raw)
        before=table(read(d/f"contour_field_{mode}.csv"))
        prior=table(read(d/f"interaction_field_11_{mode}.csv"))
        assert len(index)==4*(len(ARMS)+int(mode=="direct"))and len(fields)==4*len(ARMS)
        for s in scenes:
            if root:
                folder=root/STAGE/mode/"maps"/s
                rows=json.loads((folder/"sealed.json").read_text())
                assert [q["arm"]for q in rows]==list(ARMS)
                assert [fields[s,a]for a in ARMS]==[{k:str(v)for k,v in q.items()}for q in rows]
                assert all(sha(folder/(q["arm"]+".sgx"))==q["field"]for q in rows)
                path=root/STAGE/f"direct/results/panel_{s}.csv"if mode=="direct"else d/f"{STAGE}_inner_{s}.csv"
                assert read(path)==[r for r in raw if r["scene"]==s]
                if mode=="direct":
                    assert [q for (n,k),q in shape.items()if n==s]==[dict(mode=mode,**r)for r in read(d/f"assay_{STAGE}_direct_{s}.csv")]
            for arm in ("protected",*SOURCES):
                expected=prior[s,"joint_direct"]if arm=="network"else before[s,arm]
                assert all(index[s,arm][k]==expected[k]for k in ("sse","ok2","ok10","miss","close","obj3_hit","obj7_hit"))
            for arm in ARMS[1:]:
                m=fields[s,arm]
                q=data[s,arm]
                assert q["sha"]==m["field"]and q["points"]==m["points"]
                n=int(fields[s,q["source"]if q["source"]!="double"else "strict"]["points"])
                assert 0<=int(q["changed"])<=n and int(q["enabled"])<=int(m["points"])
                assert int(m["points"])==n*(2 if arm.endswith("_duplicate")else 1)
                ref=index[s,"protected"if mode=="inner"else "compact"]
                item=index[s,arm]
                assert item["valid"]==ref["valid"]and item["views"]==ref["views"]
                assert int(item["net"])==int(item["gained"])-int(item["harmed"])==int(item["ok10"])-int(ref["ok10"])
            for a in SOURCES:
                for k in GATES:
                    assert len({data[s,a+"_"+k+"_"+v]["changed"]for v in ACTIONS})==1
        for a in ARMS:
            def avg(key):
                return round(mean(float(index[s,a][key])for s in scenes),5)
            measures=[]
            if mode=="direct":
                for r,n in ((3,1214),(7,5870)):
                    assert sum(int(shape[s,a][f"r{r}_n"])for s in scenes)==n
                measures=[sum(int(shape[s,a][k])for s in scenes)for k in ("r3_shape","r7_shape","r3_center")]
            print(mode,a,*[sum(int(index[s,a][k])for s in scenes)for k in ("obj3_hit","obj7_hit")],
               *measures,*[avg(k)for k in ("ok10_pct","ok2_pct","miss_pct","close_pct","psnr","ssim","lpips")])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    opt=p.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    check(root/"results"if root else PUBLIC,root)
