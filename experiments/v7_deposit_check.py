"""Check that adding inactive slots is the only difference in the inactive comparison."""
import argparse
import os
import json
from statistics import mean
from pathlib import Path
from experiments.v7_results import PUBLIC,read,sha,verify_group
from experiments.v7_virtual_check import table
from experiments.v7_inner_check import validate_scores
from experiments.v7_deposit_grid import STAGE,ARMS,BASES,METHODS
from experiments.v7_compare import SCENES
from experiments.v7_protocol import PLACE


def check(d,root):
    actions=table(read(d/f"{STAGE}_edits.csv"))
    fixed=table(read(d/f"assay_{STAGE}.csv"))
    assert len(actions)==8*len(BASES)*(len(METHODS)+2)and len(fixed)==4*(len(ARMS)+4)
    if root:
        import numpy as np
        from splatgain.v5_wire import decode
        from splatgain.v7_lock import opacity
        from splatgain.v7_barrier import replace_opacity
        verify_group(root,STAGE,16)
        verify_group(root,"assay_"+STAGE,4)
        assert actions==table([v for s in (*SCENES,*PLACE)for v in read(d/f"{STAGE}_edits_{s}.csv")])
    for mode,scenes in (("direct",SCENES),("inner",PLACE)):
        raw=read(d/f"{STAGE}_{mode}.csv")
        index=validate_scores(raw,scenes,ARMS)if mode=="inner"else table(raw)
        maps=table(read(d/f"{STAGE}_{mode}_maps.csv"))
        start=table(read(d/f"sculpt_field_{mode}.csv"))
        previous=table(read(d/f"sculpt_field_{mode}_maps.csv"))
        assert len(index)==4*(len(ARMS)+int(mode=="direct"))and len(maps)==4*len(ARMS)
        for s in scenes:
            if root:
                folder=root/STAGE/mode/"maps"/s
                logs=json.loads((folder/"sealed.json").read_text())
                assert [t["arm"]for t in logs]==list(ARMS)
                assert [maps[s,a]for a in ARMS]==[{k:str(v)for k,v in q.items()}for q in logs]
                assert all(sha(folder/(t["arm"]+".sgx"))==t["field"]for t in logs)
                p=root/STAGE/f"direct/results/panel_{s}.csv"if mode=="direct"else d/f"{STAGE}_inner_{s}.csv"
                assert [t for t in raw if t["scene"]==s]==read(p)
                if mode=="direct":
                    assert [t for (n,k),t in fixed.items()if n==s]==[dict(mode=mode,**t)for t in read(d/f"assay_{STAGE}_direct_{s}.csv")]
            for a in ("protected",*BASES):
                assert maps[s,a]["field"]==previous[s,a]["field"]
                assert all(index[s,a][k]==start[s,a][k]for k in ("sse","ok2","ok10","miss","close","obj3_hit","obj7_hit"))
            for a in BASES:
                key=a+"__"
                joint=actions[s,key+"joint"]
                empty=actions[s,key+"empty"]
                assert empty["active"]=="0"
                for method in (*METHODS,"tint","empty"):
                    q=actions[s,key+method]
                    info=maps[s,key+method]
                    assert q["sha"]==info["field"]and q["source"]==a
                    assert q["old"]==maps[s,a]["points"]
                    assert int(q["old"])+int(q["new"])==int(info["points"])
                    assert 0<=int(q["active"])<=int(q["new"])<=int(q["candidates"])
                    if method in ("tint","empty","fixed","minimum","rotate","broad"):
                        assert q["new"]==joint["new"]
                    t=index[s,key+method]
                    assert t["valid"]==index[s,a]["valid"]and int(t["gained"])-int(t["harmed"])==int(t["net"])
                for k in ("ok2","ok10","miss","close","obj3_hit","obj7_hit"):
                    assert index[s,key+"tint"][k]==index[s,key+"joint"][k]
                if root:
                    def data(tag):
                        return (folder/(key+tag+".sgx")).read_bytes()
                    q=data("joint")
                    op=opacity(q)
                    op[int(joint["old"]):]=0
                    assert data("empty")==replace_opacity(q,op)
                    assert np.array_equal(decode(q)[:,:11],decode(data("tint"))[:,:11])
        for a in ARMS:
            hits=[sum(int(index[s,a][f"obj{r}_hit"])for s in scenes)for r in (3,7)]
            if mode=="direct":
                for r,n in ((3,1214),(7,5870)):
                    assert sum(int(fixed[s,a][f"r{r}_n"])for s in scenes)==n
                hits.extend(sum(int(fixed[s,a][k])for s in scenes)for k in ("r3_shape","r7_shape","r3_center","r3_blocked"))
            def avg(k):
                return round(mean(float(index[s,a][k])for s in scenes),5)
            print(mode,a,*hits,*[avg(k)for k in ("ok10_pct","ok2_pct","miss_pct","close_pct","psnr","ssim","lpips")])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--live",action="store_true")
    opt=cli.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    check(root/"results"if root else PUBLIC,root)
