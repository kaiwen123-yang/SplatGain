"""Verify the exact non-optical bytes, branches, denominators and scores."""
from pathlib import Path
from statistics import mean
import argparse
import os
import json
from experiments.v7_finish_grid import STAGE,ARMS,BASES,ACTIONS
from experiments.v7_compare import SCENES
from experiments.v7_protocol import PLACE
from experiments.v7_results import PUBLIC,read,verify_group,sha
from experiments.v7_virtual_check import table
from experiments.v7_inner_check import validate_scores


def check(d,root):
    scores=table(read(d/f"assay_{STAGE}.csv"))
    edits=table(read(d/f"{STAGE}_edits.csv"))
    assert len(scores)==4*(len(ARMS)+4)and len(edits)==8*(len(ARMS)-3)
    if root:
        import numpy as np
        from splatgain.v5_wire import TYPE
        verify_group(root,STAGE,16)
        verify_group(root,"assay_"+STAGE,4)
        assert edits==table([r for s in (*SCENES,*PLACE)for r in read(d/f"{STAGE}_edits_{s}.csv")])
    for mode,scenes in (("direct",SCENES),("inner",PLACE)):
        fields=table(read(d/f"{STAGE}_{mode}_maps.csv"))
        previous=table(read(d/f"supported_field_{mode}_maps.csv"))
        before=table(read(d/f"supported_field_{mode}.csv"))
        raw=read(d/f"{STAGE}_{mode}.csv")
        index=table(raw)if mode=="direct"else validate_scores(raw,scenes,ARMS)
        assert len(index)==4*(len(ARMS)+int(mode=="direct"))and len(fields)==4*len(ARMS)
        for s in scenes:
            if root:
                folder=root/STAGE/mode/"maps"/s
                logs=json.loads((folder/"sealed.json").read_text())
                assert [fields[s,k]for k in ARMS]==[{k:str(v)for k,v in r.items()}for r in logs]
                assert all(sha(folder/(r["arm"]+".sgx"))==r["field"]for r in logs)
                path=root/STAGE/f"direct/results/panel_{s}.csv"if mode=="direct"else d/f"{STAGE}_inner_{s}.csv"
                assert read(path)==[r for r in raw if r["scene"]==s]
                if mode=="direct":
                    assert [r for (n,_),r in scores.items()if n==s]==[dict(mode=mode,**q)for q in read(d/f"assay_{STAGE}_direct_{s}.csv")]
            for key,original in BASES.items():
                src=key+"__source"
                assert fields[s,src]["field"]==previous[s,original]["field"]
                assert all(index[s,src][k]==before[s,original][k]for k in ("ok10","sse","close","miss","ok2","obj3_hit","obj7_hit"))
                if root:
                    source=(folder/(src+".sgx")).read_bytes()
                    x=np.frombuffer(source,TYPE,count=int(fields[s,src]["points"]),offset=40)
                for t in ACTIONS:
                    name=key+"__"+t
                    r=edits[s,name]
                    item=index[s,name]
                    assert fields[s,name]["field"]==r["sha"]and r["source"]==original
                    assert 0<=int(r["changed"])<=int(r["allowed"])<=int(r["points"])
                    assert int(item["net"])==int(item["gained"])-int(item["harmed"])and item["valid"]==index[s,src]["valid"]
                    if root:
                        byte=(folder/(name+".sgx")).read_bytes()
                        y=np.frombuffer(byte,TYPE,count=len(x),offset=40)
                        assert byte[:40]==source[:40]and (x["p"]==y["p"]).all()and (x["q"]==y["q"]).all()
                        assert (x["rgba"][:,1:]==y["rgba"][:,1:]).all()
                        changed=(x["s"]!=y["s"]).any(1)|(x["rgba"][:,0]!=y["rgba"][:,0])
                        assert changed.sum()==int(r["changed"])
        for a in ARMS:
            def average(k):
                return round(mean(float(index[s,a][k])for s in scenes),6)
            hit=[sum(int(index[s,a][f"obj{r}_hit"])for s in scenes)for r in (3,7)]
            if mode=="direct":
                for r,n in ((3,1214),(7,5870)):
                    assert sum(int(scores[s,a][f"r{r}_n"])for s in scenes)==n
                    hit.append(sum(int(scores[s,a][f"r{r}_shape"])for s in scenes))
            print(mode,a,*hit,*[average(k)for k in ("ok10_pct","ok2_pct","miss_pct","close_pct","psnr","ssim","lpips")])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    opt=p.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    check(root/"results"if root else PUBLIC,root)
