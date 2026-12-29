"""Verify the shared optical caps on actual quantized fields before interpreting the silhouettes."""
import argparse
import os
import json
from pathlib import Path
from statistics import mean
from experiments.v7_results import PUBLIC,read,sha,verify_group
from experiments.v7_gap_grid import STAGE,BASES,OPTIONS,ARMS
from experiments.v7_virtual_check import table
from experiments.v7_compare import SCENES
from experiments.v7_protocol import PLACE
from experiments.v7_inner_check import validate_scores


def check(d,root):
    edits=table(read(d/f"{STAGE}_edits.csv"))
    profiles=table(read(d/f"assay_{STAGE}.csv"))
    assert len(edits)==8*(len(ARMS)-2)and len(profiles)==4*(len(ARMS)+4)
    if root:
        import numpy as np
        from splatgain.v7_countercommit import rearrange
        from splatgain.v7_lock import opacity
        from splatgain.v7_barrier import replace_opacity
        from splatgain.v5_wire import decode
        verify_group(root,STAGE,16)
        verify_group(root,"assay_"+STAGE,4)
        assert edits==table([r for s in (*SCENES,*PLACE)for r in read(d/f"{STAGE}_edits_{s}.csv")])
    for mode,group in (("direct",SCENES),("inner",PLACE)):
        fields=table(read(d/f"{STAGE}_{mode}_maps.csv"))
        raw=read(d/f"{STAGE}_{mode}.csv")
        values=table(raw)if mode=="direct"else validate_scores(raw,group,ARMS)
        original=table(read(d/f"deposit_field_{mode}_maps.csv"))
        assert len(fields)==4*len(ARMS)and len(values)==4*(len(ARMS)+int(mode=="direct"))
        for s in group:
            if root:
                path=root/STAGE/mode/"maps"/s
                saved=json.loads((path/"sealed.json").read_text())
                assert [fields[s,k]for k in ARMS]==[{k:str(v)for k,v in r.items()}for r in saved]
                assert all(sha(path/(r["arm"]+".sgx"))==r["field"]for r in saved)
                f=root/STAGE/f"direct/results/panel_{s}.csv"if mode=="direct"else d/f"{STAGE}_inner_{s}.csv"
                assert [r for r in raw if r["scene"]==s]==read(f)
                if mode=="direct":
                    assert [r for (n,k),r in profiles.items()if n==s]==[dict(mode=mode,**q)for q in read(d/f"assay_{STAGE}_direct_{s}.csv")]
            for k in BASES:
                prefix=k+"__"
                rows={a:edits[s,prefix+a]for a in OPTIONS}
                n=int(rows["empty"]["old"])
                for a,q in rows.items():
                    m=fields[s,prefix+a]
                    assert m["field"]==q["sha"]and n+int(q["new"])==int(m["points"])
                    assert 0<=int(q["active"])<=int(q["new"])and int(q["old"])==n
                    if a in ("empty","joint"):
                        assert m["field"]==original[s,prefix+a]["field"]
                    if a.endswith("_roll"):
                        assert all(rows[a[:-5]][key]==q[key]for key in ("active","amount"))
                    score=values[s,prefix+a]
                    assert int(score["net"])==int(score["gained"])-int(score["harmed"])
                assert int(rows["empty"]["amount"])==0
                assert int(rows["wide"]["amount"])<=int(rows["tight"]["amount"])<=int(rows["joint"]["amount"])
                assert all(values[s,prefix+"wide"][z]==values[s,prefix+"wide_tint"][z]for z in ("ok10","ok2","miss","close","obj3_hit","obj7_hit"))
                if root:
                    def data(a):
                        return (path/(prefix+a+".sgx")).read_bytes()
                    ref=data("empty")
                    source=opacity(data("joint"))
                    for a,q in rows.items():
                        b=data(a)
                        u=opacity(b)
                        assert int(q["amount"])==int(u[n:].sum())
                        assert int(q["active"])==int((u[n:]>0).sum())
                        if a=="wide_tint":
                            assert np.array_equal(decode(b)[:,:11],decode(data("wide"))[:,:11])
                            continue
                        assert replace_opacity(ref,u)==b
                        if a.endswith("_roll"):
                            assert b==rearrange(ref,data(a[:-5]),n)
                        else:
                            assert (source[:n]==u[:n]).all()and (u<=source).all()
                    assert (opacity(data("zero"))<=opacity(data("tight"))).all()
                    assert (opacity(data("wide"))<=opacity(data("tight"))).all()
        for name in ARMS:
            def avg(k):
                return round(mean(float(values[s,name][k])for s in group),5)
            hits=[sum(int(values[s,name][f"obj{r}_hit"])for s in group)for r in (3,7)]
            if mode=="direct":
                hits.extend(sum(int(profiles[s,name][k])for s in group)for k in ("r3_shape","r7_shape","r3_center","r3_blocked"))
            print(mode,name,*hits,*[avg(k)for k in ("ok10_pct","ok2_pct","miss_pct","close_pct","psnr","ssim","lpips")])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--live",action="store_true")
    opt=cli.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    check(root/"results"if root else PUBLIC,root)
