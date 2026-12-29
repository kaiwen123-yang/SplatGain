"""Audit the paired old-surface control and underlying optical writes."""
import argparse
import os
from pathlib import Path
import json
import math
from statistics import mean
from experiments.v7_keep_grid import STAGE,ARMS,BASES,OPTIONS
from experiments.v7_results import PUBLIC,read,verify_group,sha
from experiments.v7_compare import SCENES
from experiments.v7_protocol import PLACE
from experiments.v7_virtual_check import table
from experiments.v7_inner_check import validate_scores


def check(d,root):
    actions=table(read(d/f"{STAGE}_edits.csv"))
    fixed=table(read(d/f"assay_{STAGE}.csv"))
    assert len(actions)==8*(len(ARMS)-3)and len(fixed)==4*(len(ARMS)+4)
    if root:
        import numpy as np
        from splatgain.v5_wire import decode
        verify_group(root,STAGE,16)
        verify_group(root,"assay_"+STAGE,4)
        assert actions==table([r for s in (*SCENES,*PLACE)for r in read(d/f"{STAGE}_edits_{s}.csv")])
    for mode,scenes in (("direct",SCENES),("inner",PLACE)):
        raw=read(d/f"{STAGE}_{mode}.csv")
        scores=table(raw)if mode=="direct"else validate_scores(raw,scenes,ARMS)
        origin=table(read(d/f"finish_field_{mode}_maps.csv"))
        maps=table(read(d/f"{STAGE}_{mode}_maps.csv"))
        assert len(scores)==4*(len(ARMS)+int(mode=="direct"))and len(maps)==4*len(ARMS)
        for s in scenes:
            if root:
                folder=root/STAGE/mode/"maps"/s
                saved=json.loads((folder/"sealed.json").read_text())
                assert [maps[s,k]for k in ARMS]==[{k:str(v)for k,v in t.items()}for t in saved]
                assert all(sha(folder/(t["arm"]+".sgx"))==t["field"]for t in saved)
                path=root/STAGE/f"direct/results/panel_{s}.csv"if mode=="direct"else d/f"{STAGE}_inner_{s}.csv"
                assert read(path)==[r for r in raw if r["scene"]==s]
                if mode=="direct":
                    assert [q for (scene,k),q in fixed.items()if scene==s]==[dict(mode=mode,**r)for r in read(d/f"assay_{STAGE}_direct_{s}.csv")]
            for a in ARMS[:3]:
                assert maps[s,a]["field"]==origin[s,a]["field"]
            for key in BASES:
                prefix=key+"__"
                assert maps[s,prefix+"end"]["field"]==origin[s,prefix+"two"]["field"]
                if root:
                    dest=decode((folder/(prefix+"end.sgx")).read_bytes())
                for a in OPTIONS:
                    q=actions[s,prefix+a]
                    m=maps[s,prefix+a]
                    assert m["field"]==q["sha"]and q["points"]==m["points"]
                    assert 0.<=float(q["old_weight"])<=int(q["old"])
                    assert 0.<=float(q["new_weight"])<=int(q["points"])-int(q["old"])
                    if root:
                        raw_g=decode((folder/(prefix+a+".sgx")).read_bytes())
                        assert np.array_equal(raw_g[:,11:],dest[:,11:])
                    score=scores[s,prefix+a]
                    assert int(score["gained"])-int(score["harmed"])==int(score["net"])
                p,v=[actions[s,prefix+n]for n in ("guard","roll")]
                assert all(math.isclose(float(p[k]),float(v[k]),abs_tol=.00001)
                           for k in ("old_weight","new_weight","strong","inactive"))
        for a in ARMS:
            def total(k):
                return sum(int(scores[s,a][k])for s in scenes)
            def average(k):
                return round(mean(float(scores[s,a][k])for s in scenes),5)
            counts=[total("obj3_hit"),total("obj7_hit")]
            if mode=="direct":
                for r,n in ((3,1214),(7,5870)):
                    assert sum(int(fixed[s,a][f"r{r}_n"])for s in scenes)==n
                    counts.append(sum(int(fixed[s,a][f"r{r}_shape"])for s in scenes))
            print(mode,a,*counts,total("gained"),total("harmed"),total("net"),
                     *[average(k)for k in ("ok10_pct","ok2_pct","miss_pct","close_pct","psnr","ssim","lpips")])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    opt=p.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    check(root/"results"if root else PUBLIC,root)
