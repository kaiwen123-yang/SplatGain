"""Audit missing coverage, false foreground and an exact untouched-depth colour control."""
import os
import argparse
import json
from pathlib import Path
from experiments.v7_results import PUBLIC,read,sha,verify_group,COR

STAGE="return_watch"
SCENES=tuple(COR)
ORIGINS=("joint_empty","joint_open","joint_tight","joint_fitted","joint_finish")
ARMS=(*ORIGINS,"appearance","guard","bilateral","earned","roll","small","measured","old")
KEYS=("valid","ok10","ok2","miss","close","distant")


def check(d,root,build_only):
    rows=read(d/f"{STAGE}_write.csv")
    assert len(rows)==12*len(ARMS)
    if root:
        from experiments.v7_return_watch import donors,tint
        verify_group(root,STAGE+"_build",6)
        assert rows==[r for m in ("direct","prior")for s in SCENES for r in read(d/f"{STAGE}_write_{m}_{s}.csv")]
        for m in ("direct","prior"):
            for s in SCENES:
                folder=root/STAGE/m/"maps"/s
                values={q["arm"]:q for q in json.loads((folder/"sealed.json").read_text())}
                assert tuple(values)==ARMS
                assert abs(values["earned"]["weight"]-values["roll"]["weight"])<1.e-5
                assert all(sha(folder/(name+".sgx"))==q["field"]for name,q in values.items())
                current=donors(s,m)
                current["appearance"]=tint(current["joint_empty"],current["joint_finish"])
                for name,code in current.items():
                    assert (folder/(name+".sgx")).read_bytes()==code
    groups={k:[r for r in rows if r["part"]==k]for k in ("selected","rest")}
    if not build_only:
        query=read(d/f"{STAGE}_read.csv")
        assert len(query)==6*(len(ARMS)+1)
        if root:
            verify_group(root,STAGE+"_score",6)
            assert query==[dict(mode=m,**r)for m in ("direct","prior")for s in SCENES
                        for r in read(root/STAGE/m/f"results/panel_{s}.csv")]
        groups["query"]=[r for r in query if r["arm"]!="compact"]
    for k,group in groups.items():
        index={(r["scene"],r["mode"],r["arm"]):r for r in group}
        assert len(index)==len(group)==6*len(ARMS)
        for m in ("direct","prior"):
            for s in SCENES:
                original=index[s,m,"joint_empty"]
                assert all(index[s,m,"appearance"][a]==original[a]for a in KEYS)
                for name in ARMS:
                    r=index[s,m,name]
                    assert r["valid"]==original["valid"]
                    assert sum(int(r[a])for a in ("ok10","miss","close","distant"))==int(r["valid"])
                    if k=="selected":
                        assert int(r["writes"])==18
                    if k=="query":
                        assert int(r["ok10"])-int(r["net"])==int(original["ok10"])-int(original["net"])
                        if (d/f"return_quality_{m}.csv").exists()and name in ORIGINS:
                            before,=[v for v in read(d/f"return_quality_{m}.csv")if v["scene"]==s and v["arm"]==name]
                            assert all(r[a]==before[a]for a in (*KEYS,"sse"))
            for name in ARMS:
                def sm(field,arm=name):
                    return sum(int(index[s,m,arm][field])for s in SCENES)
                extra=[sm("harmed")-sm("harmed","joint_empty")]if k=="query"else []
                print(k,m,name,*[round(100.*sm(a)/sm("valid"),6)for a in ("ok10","ok2","miss","close")],
                      *[sm(a)-sm(a,"joint_empty")for a in ("ok10","miss","close")],*extra)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    p.add_argument("--build-only",action="store_true")
    o=p.parse_args()
    root=Path(os.environ["SG_RUN"])if o.live else None
    check(root/"results"if root else PUBLIC,root,o.build_only)
