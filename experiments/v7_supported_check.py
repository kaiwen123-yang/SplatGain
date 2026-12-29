"""Check source identities, optimization budgets, saved state sizes and rendered counts."""
import argparse
import json
import math
import os
from pathlib import Path
from statistics import mean
from experiments.v7_supported_grid import STAGE,STEPS,ARMS,TREATMENTS,SOURCES
from experiments.v7_results import PUBLIC,read,verify_group,sha
from experiments.v7_virtual_check import table
from experiments.v7_inner_check import validate_scores
from experiments.v7_compare import SCENES
from experiments.v7_protocol import PLACE


def check(d,root):
    changes=table(read(d/f"{STAGE}_edits.csv"))
    shape=table(read(d/f"assay_{STAGE}.csv"))
    assert len(changes)==8*(len(ARMS)-1-len(SOURCES))and len(shape)==4*(len(ARMS)+4)
    if root:
        verify_group(root,STAGE,16)
        verify_group(root,"assay_"+STAGE,4)
        assert changes==table([r for s in (*SCENES,*PLACE)for r in read(d/f"{STAGE}_edits_{s}.csv")])
    for mode,group in (("direct",SCENES),("inner",PLACE)):
        fields=table(read(d/f"{STAGE}_{mode}_maps.csv"))
        old={t:table(read(d/f"{t}_{mode}_maps.csv"))for t in ("sculpt_field","gap_field")}
        prior={t:table(read(d/f"{t}_{mode}.csv"))for t in old}
        raw=read(d/f"{STAGE}_{mode}.csv")
        index=table(raw)if mode=="direct"else validate_scores(raw,group,ARMS)
        assert len(index)==4*(len(ARMS)+int(mode=="direct"))and len(fields)==4*len(ARMS)
        for s in group:
            if root:
                path=root/STAGE/mode/"maps"/s
                actual=json.loads((path/"sealed.json").read_text())
                assert [fields[s,k]for k in ARMS]==[{k:str(v)for k,v in q.items()}for q in actual]
                assert all(sha(path/(a["arm"]+".sgx"))==a["field"]for a in actual)
                p=root/STAGE/f"direct/results/panel_{s}.csv"if mode=="direct"else d/f"{STAGE}_inner_{s}.csv"
                assert read(p)==[v for v in raw if v["scene"]==s]
                if mode=="direct":
                    assert [q for (z,_),q in shape.items()if z==s]==[dict(mode=mode,**q)for q in read(d/f"assay_{STAGE}_direct_{s}.csv")]
            for name,(source,arm) in SOURCES.items():
                assert fields[s,name]["field"]==old[source][s,arm]["field"]
                assert all(index[s,name][k]==prior[source][s,arm][k]for k in ("sse","ok10","miss","close","ok2","obj3_hit","obj7_hit"))
                for method in TREATMENTS[name]:
                    earlier=0.
                    for step in STEPS:
                        tag=f"{name}_{method}_{step}"
                        r=changes[s,tag]
                        assert int(r["steps"])==step and int(r["optimized_views"])==step*3
                        assert r["source"]==name and r["rule"]==method
                        assert r["points"]==fields[s,name]["points"]==fields[s,tag]["points"]
                        assert math.isfinite(float(r["loss"]))and float(r["elapsed"])>earlier
                        earlier=float(r["elapsed"])
                        v=index[s,tag]
                        assert int(v["net"])==int(v["gained"])-int(v["harmed"])
                        assert v["valid"]==index[s,name]["valid"]
        for name in ARMS:
            def avg(k):
                return round(mean(float(index[s,name][k])for s in group),5)
            hits=[sum(int(index[s,name][f"obj{r}_hit"])for s in group)for r in (3,7)]
            if mode=="direct":
                for r,n in ((3,1214),(7,5870)):
                    assert sum(int(shape[s,name][f"r{r}_n"])for s in group)==n
                hits.extend(sum(int(shape[s,name][k])for s in group)for k in ("r3_shape","r7_shape","r3_center","r3_blocked"))
            print(mode,name,*hits,*[avg(k)for k in ("ok10_pct","ok2_pct","miss_pct","close_pct","psnr","ssim","lpips")])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--live",action="store_true")
    opt=cli.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    check(root/"results"if root else PUBLIC,root)
