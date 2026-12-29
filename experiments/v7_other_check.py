"""Verify loss, recovery, holes and false foreground on exactly matched cameras."""
import argparse
import os
from pathlib import Path
from experiments.v7_results import PUBLIC,read,verify_group
from experiments.v7_revisit_parts_check import ACTORS,SCENES

STAGE="other_views"
OPTIONS=("empty","full","safe","positive","positive_old","positive_birth","remaining","remaining_clean","agree",
         "lower_guard","only_fill","additive","wide","guard","strict","lower","higher","weak","shuffled",
         "lower_guard_coverage","lower_guard_ten","guard_coverage","guard_ten")


def check(d,root):
    data=read(d/f"{STAGE}.csv")
    q={(t["scene"],t["mode"],t["actor"],t["rule"]):t for t in data}
    assert len(data)==len(q)==len(OPTIONS)*len(ACTORS)*6
    refs={(r["scene"],r["mode"],r["actor"],r["update"],int(r["subset"])):r
          for r in read(d/"revisit_parts.csv")}
    if root:
        verify_group(root,STAGE,12)
        assert data==[v for m in ("direct","prior")for s in SCENES for v in read(d/f"{STAGE}_{m}_{s}.csv")]
    for m in ("direct","prior"):
        for actor in ACTORS:
            for rule in OPTIONS:
                for s in SCENES:
                    v=q[s,m,actor,rule]
                    ref=q[s,m,actor,"empty"]
                    def diff(k):
                        return int(v[k])-int(ref[k])
                    assert diff("valid")==0 and diff("ok10")==int(v["repaired"])-int(v["damaged"])
                    assert diff("close")==int(v["new_close"])-int(v["cleared"])
                    assert diff("miss")==int(v["lost"])-int(v["covered"])
                    subset={"empty":0,"full":7,"safe":7,"positive":6,"positive_old":2,"positive_birth":4}
                    if rule in subset:
                        prior=refs[s,m,actor,"full"if rule=="full"else "safe",subset[rule]]
                        assert all(prior[k]==v[k]for k in ("ok10","ok2","miss","close","valid","new_close"))
                        assert prior["damage"]==v["damaged"]and prior["repair"]==v["repaired"]
                    if rule in ("guard_coverage","guard_ten","lower_guard_coverage","lower_guard_ten"):
                        base=q[s,m,actor,rule.rsplit("_",1)[0]]
                        assert all(int(v[k])<=int(base[k])for k in ("lower","raised","birth"))
                def count(k,relative=False):
                    return sum(int(q[s,m,actor,rule][k])-(int(q[s,m,actor,"empty"][k])if relative else 0)
                               for s in SCENES)
                print(m,actor,rule,*[count(k)for k in ("lower","raised","birth")],
                      *[count(k,True)for k in ("ok10","ok2","miss","close")],
                      *[count(k)for k in ("repaired","damaged","lost","covered","new_close","edge_loss")])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    opt=p.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    check(root/"results"if root else PUBLIC,root)
