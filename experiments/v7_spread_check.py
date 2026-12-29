"""The two schedules share their start and independent query. Guarded outputs have a separate admission rule."""
import os
import argparse
from pathlib import Path
import json
from experiments.v7_results import PUBLIC,read,sha,verify_group,COR

STAGE="spread"
SCENES=tuple(COR)
ARMS=("joint_empty","joint_tight","joint_fitted","joint_finish","spread","expand","tint","guard","light","half")
KEYS=("ok10","ok2","miss","close","distant","valid")


def check(d,root,only):
    write=read(d/f"{STAGE}_write.csv")
    assert len(write)==12*len(ARMS)
    groups={k:[t for t in write if t["part"]==k]for k in ("union","outside")}
    if root:
        from experiments.v7_return_watch import donors
        verify_group(root,STAGE+"_build",6)
        assert write==[t for m in ("direct","prior")for s in SCENES for t in read(d/f"{STAGE}_write_{m}_{s}.csv")]
        for s in SCENES:
            for m in ("direct","prior"):
                path=root/STAGE/m/"maps"/s
                logs=json.loads((path/"sealed.json").read_text())
                assert [q["arm"]for q in logs]==list(ARMS)
                assert all(sha(path/(q["arm"]+".sgx"))==q["field"]for q in logs)
                old=donors(s,m)
                for a in ARMS[:4]:
                    assert (path/(a+".sgx")).read_bytes()==old[a]
    if not only:
        query=read(d/f"{STAGE}_read.csv")
        assert len(query)==6*(len(ARMS)+1)
        groups["query"]=[q for q in query if q["arm"]!="compact"]
        if root:
            verify_group(root,STAGE+"_score",6)
            assert query==[dict(mode=m,**q)for m in ("direct","prior")for s in SCENES
                          for q in read(root/STAGE/m/f"results/panel_{s}.csv")]
    for k,values in groups.items():
        pool={(t["mode"],t["scene"],t["arm"]):t for t in values}
        assert len(pool)==len(values)==6*len(ARMS)
        for m in ("direct","prior"):
            for s in SCENES:
                initial=pool[m,s,"joint_empty"]
                assert all(initial[a]==pool[m,s,"tint"][a]for a in KEYS)
                for a in ARMS:
                    t=pool[m,s,a]
                    assert t["valid"]==initial["valid"]
                    assert sum(int(t[key])for key in ("ok10","close","miss","distant"))==int(t["valid"])
                    if k!="query":
                        assert (t["small"],t["wide"],t["gradient_steps"])==("18","72","24")
                        if k=="union":
                            assert int(t["writes"])==90-int(t["intersection"])
                    elif a in ARMS[:4]and (d/"return_watch_read.csv").exists():
                        other,=[q for q in read(d/"return_watch_read.csv")if q["scene"]==s and q["mode"]==m and q["arm"]==a]
                        assert all(t[x]==other[x]for x in (*KEYS,"sse"))
            for a in ARMS:
                def total(key,arm=a):
                    return sum(int(pool[m,s,arm][key])for s in SCENES)
                print(k,m,a,*[round(100.*total(key)/total("valid"),6)for key in ("ok10","ok2","miss","close")],
                      *[total(key)-total(key,"joint_empty")for key in ("ok10","miss","close")])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--live",action="store_true")
    cli.add_argument("--build-only",action="store_true")
    opt=cli.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    check(root/"results"if root else PUBLIC,root,opt.build_only)
