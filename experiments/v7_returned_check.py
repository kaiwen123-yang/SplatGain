"""Validate the original strict threshold and separately assess the returned-trajectory comparison."""
import argparse
import os
from pathlib import Path
from experiments.v7_results import PUBLIC,read,verify_group,COR


def check(d,root,score):
    rows=read(d/"returned_pose.csv")
    idx={(r["scene"],r["resolution"]):r for r in rows}
    assert len(rows)==len(idx)==6
    for r in rows:
        s=r["scene"]
        assert int(r["writes"])==(190,196,192)[COR.index(s)]and r["resolution"]in ("low","native")
        if r["valid"]=="1":
            assert r["paired"]==r["writes"]and r["exact"]=="1"and r["drops"]==r["status"]=="0"
            assert min(int(r[x])for x in ("go_points","own_points"))>0
            assert int(r["strict"])==int(max(float(r["max_m"]),float(r["max_rad"]))<1.e-6)
        else:
            assert r["valid"]==r["strict"]=="0"
    if root:
        from experiments import v7_returned
        verify_group(root,"returned_pose",6)
        for s,level in idx:
            actual,_=v7_returned.check(s,level)
            assert {k:str(x)for k,x in actual.items()}==idx[s,level]
            original,_=v7_returned.inspect(s,level)
            assert all(original[k]==x for k,x in actual.items()if k!="own_points")
    print("returned",len(rows),"complete",sum(int(v["valid"])for v in rows),"strict",sum(int(r["strict"])for r in rows))
    if not score:
        return
    data=read(d/"returned_score.csv")
    prior={(v["scene"],v["arm"]):v for v in read(d/"prior_score.csv")}
    if root:
        verify_group(root,"returned_score",3)
        assert data==[row for i in (1,2,3)for row in read(d/f"returned_score_{i}.csv")]
    for s in COR:
        fields=[t for t in data if t["scene"]==s]
        methods=["protected",*(p+"_"+k for k in ("low","native")if idx[s,k]["valid"]=="1"for p in ("self","go"))]
        assert [t["arm"]for t in fields]==[a+"_"+camera for camera in ("identity","full")for a in methods]
        for t in fields:
            assert all(t[k]==prior[s,"identity"][k]for k in ("valid","views","lost"))
            assert int(t["ok10"])-int(fields[0]["ok10"])==int(t["net"])==int(t["gained"])-int(t["harmed"])
            if t["arm"].startswith("protected_"):
                baseline=prior[s,t["arm"].split("_")[-1]]
                assert all(t[k]==baseline[k]for k in ("ok10","ok2","sse","miss","close"))
    for tag in dict.fromkeys(t["arm"]for t in data):
        series=[q for q in data if q["arm"]==tag]
        def pct(k):
            return round(100*sum(int(t[k])for t in series)/sum(int(t["valid"])for t in series),5)
        print(tag,len(series),*[pct(k)for k in ("ok10","ok2","miss","close")],
             *[round(sum(float(t[k])for t in series)/len(series),6)for k in ("psnr","ssim","lpips")])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    p.add_argument("--inputs",action="store_true")
    args=p.parse_args()
    root=Path(os.environ["SG_RUN"])if args.live else None
    check(root/"results" if root else PUBLIC,root,not args.inputs)
