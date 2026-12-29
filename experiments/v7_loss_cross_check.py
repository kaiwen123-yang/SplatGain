"""Match every schedule's coverage and error transitions to the same before map and query."""
import os
import argparse
from pathlib import Path
from experiments.v7_results import PUBLIC,read,verify_group,COR

STAGE="loss_cross"
SCENES=tuple(COR)
INPUTS={"before":("return_watch","joint_empty"),
        "open":("return_watch","joint_open"),"insert":("return_watch","joint_tight"),
        "fit18":("return_watch","joint_fitted"),"finish18":("return_watch","joint_finish"),
        "guard18":("return_watch","earned"),"light18":("return_watch","small"),
        "fit72":("spread","spread"),"finish72":("spread","expand"),
        "guard72":("spread","guard"),"light72":("spread","light"),"half72":("spread","half")}
KEYS=("valid","ok10","ok2","close","miss","harm","fix","new_close","reduced_close","new_miss",
      "reduced_miss","harm_close","harm_miss","harm_fine","fix_fine","edge_loss")


def check(d,root):
    data=read(d/f"{STAGE}.csv")
    r={(q["mode"],q["scene"],q["arm"]):q for q in data}
    assert len(data)==len(r)==6*len(INPUTS)
    if root:
        verify_group(root,STAGE,6)
        assert data==[q for m in ("direct","prior")for s in SCENES for q in read(d/f"{STAGE}_{m}_{s}.csv")]
    matches=0
    for m in ("direct","prior"):
        control={(t["scene"],t["arm"]):t for t in read(d/f"neighbors_route_11_{m}.csv")}
        for s in SCENES:
            first=r[m,s,"before"]
            assert all(first[k]==control[s,"M_joint_safe"][k]for k in ("valid","views","ok10","ok2","close","miss"))
            for a,(group,key)in INPUTS.items():
                current=r[m,s,a]
                assert all(first[k]==current[k]for k in ("views","valid"))
                for metric,gain,cost in (("ok10","fix","harm"),("ok2","fix_fine","harm_fine"),
                                          ("close","new_close","reduced_close"),("miss","new_miss","reduced_miss")):
                    assert int(current[metric])-int(first[metric])==int(current[gain])-int(current[cost])
                assert int(current["harm_close"])+int(current["harm_miss"])<=int(current["harm"])
                p=d/f"{group}_read.csv"
                if p.exists():
                    item,=[q for q in read(p)if q["mode"]==m and q["scene"]==s and q["arm"]==key]
                    assert all(item[k]==current[k]for k in ("views","valid","ok2","ok10","close","miss"))
                    matches+=1
        for a in INPUTS:
            def sm(k,arm=a):
                return sum(int(r[m,s,arm][k])for s in SCENES)
            print(m,a,*[round(100.*sm(k)/sm("valid"),6)for k in ("ok10","ok2","miss","close")],
                  *[sm(k)-sm(k,"before")for k in ("ok10","miss","close")],
                  *[sm(k)for k in ("fix","harm","new_close","new_miss","edge_loss")])
    print("matched to complete quality tables",matches,"of",len(data))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--live",action="store_true")
    arg=cli.parse_args()
    root=Path(os.environ["SG_RUN"])if arg.live else None
    check(root/"results"if root else PUBLIC,root)
