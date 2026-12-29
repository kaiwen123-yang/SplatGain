"""Check all reopened pairs including exact signed losses and additions."""
import argparse
import os
import json
from pathlib import Path
from experiments.v7_results import PUBLIC,read,verify_group,COR,sha

STAGE="pair_shift"
SCENES=tuple(COR)
ARMS=("pair","ten_pair","old_only","deposit_only","half","rotate")
LOOKUP={a:("spread_protect",a)for a in ("base","full","coverage","ten")}
LOOKUP.update({a:(STAGE,a)for a in ARMS})


def check(d,root):
    if root:
        from experiments.v7_pair_shift import fields
        verify_group(root,STAGE,12)
        for s in SCENES:
            for m in ("direct","prior"):
                path=root/STAGE/m/"maps"/s
                for q in json.loads((path/"sealed.json").read_text()):
                    assert sha(path/(q["arm"]+".sgx"))==q["field"]
                items,_,_=fields(s,m)
                assert all((path/(k+".sgx")).read_bytes()==v for k,v in items.items())
        for a in (STAGE,STAGE+"_actions"):
            assert read(d/(a+".csv"))==[t for m in ("direct","prior")for s in SCENES for t in read(d/f"{a}_{m}_{s}.csv")]
    def table(name):
        rows=read(d/(name+".csv"))
        q={(t["mode"],t["scene"],t["arm"]):t for t in rows}
        assert len(q)==len(rows)
        return q
    q=table(STAGE)
    old=table("spread_protect")
    actions=table(STAGE+"_actions")
    assert len(q)==6*len(LOOKUP)and len(actions)==6*len(ARMS)
    for m in ("direct","prior"):
        for a in LOOKUP:
            for s in SCENES:
                t=q[m,s,a]
                if a not in ARMS:
                    assert old[m,s,a]==t
                else:
                    v=actions[m,s,a]
                    assert int(v["volume"])==int(v["increase"])+int(v["decrease"])
                for k,i,j in (("ok10","fix","harm"),("miss","new_miss","reduced_miss"),("close","new_close","reduced_close")):
                    assert int(t[k])-int(q[m,s,"base"][k])==int(t[i])-int(t[j])
            def sm(k,arm=a):
                return sum(int(q[m,s,arm][k])for s in SCENES)
            print(m,a,*[sm(k)-sm(k,"base")for k in ("ok10","ok2","miss","close")],
                   *[sm(k)for k in ("fix","harm","new_miss","new_close")])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    opt=p.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    check(root/"results"if root else PUBLIC,root)
