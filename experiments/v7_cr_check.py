"""Recheck corridor diagnostics offline from public aggregates, or compare to the private job receipts."""
import csv
from pathlib import Path
import json
import hashlib
import os
import sys
from collections import Counter

ROOT=Path(__file__).resolve().parents[1]
GROUPS={"cr_raw":("cr_rays",),"cr_camera":("cr_camera","cr_motion"),
        "cr_transfer":("cr_transfer","cr_inputs"),"cr_readout":("cr_readout","cr_writes")}
NAMES={"cr_rays":(6,12),"cr_camera":(26,7),"cr_transfer":(18,10),
       "cr_readout":(24,7),"cr_writes":(12,7)}
KEYS=("valid","ok2","ok10","miss","close","distant","gain","harm")
FOLDS=(1,2,3)


def read(f):
    with f.open(encoding="ascii")as stream:
        return list(csv.DictReader(stream))


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def receipts(base,groups):
    for group,names in groups.items():
        result=json.loads((base/"receipts"/(group+".json")).read_text())
        assert not result["failed"]and set(result["done"])=={"1","2","3"}
        for n,h in result["done"].items():
            file=base/"receipts"/f"{group}_{n}.json"
            record=json.loads(file.read_text())
            assert digest(file)==h and record["exit"]==0 and record["log_sha"]==digest(base/"log"/record["log"])
            assert record["inputs"]["source"]==digest(ROOT/"experiments"/(names[0].replace("cr_","v7_cr_")+".py"))
            for name in names:
                key=f"results/{name}_{n}.csv"
                assert digest(base/key)==record["outputs"][key]
        for name in names:
            assert read(base/"results"/(name+".csv"))==sum(
                (read(base/"results"/f"{name}_{n}.csv")for n in FOLDS),[])


def counts(rows):
    return Counter({k:sum(int(x[k])for x in rows)for k in KEYS})


def check(rows,shape,fixed,writes=False):
    assert len(rows)==3*shape[0]*shape[1]
    panel={}
    for fold in FOLDS:
        group=[x for x in rows if int(x["fold"])==fold]
        arms={x["arm"] for x in group}
        bands={x["band"] for x in group}
        table={(x["arm"],x["band"]):counts([x])for x in group}
        assert (len(arms),len(bands))==shape and len(table)==len(group)==len(arms)*len(bands)
        for (arm,part),a in table.items():
            ref=table["map",part]
            assert a["valid"]==ref["valid"]==a["ok10"]+a["miss"]+a["close"]+a["distant"]
            assert 0<=a["ok2"]<=a["ok10"] and min(a.values())>=0
            assert a["ok10"]-ref["ok10"]==a["gain"]-a["harm"]
            assert a["harm"]<=ref["ok10"]and a["gain"]<=a["ok10"]
        for arm in arms:
            for parts in (("near","mid","far"),("smooth","other"),("zero","one","many"),("pair","conflict","no_pair")):
                if parts[0]in bands:
                    assert sum((table[arm,p]for p in parts),Counter())==table[arm,"all"]
        if not writes:
            for k in KEYS[:6]:
                assert table["map","all"][k]==int(fixed[fold][k])
        else:
            assert table["map","all"]["valid"]==(29820403,31020233,30033848)[fold-1]
        panel[fold]=table
    return panel


def main():
    assert __debug__ and sys.argv[1:]in ([],["--live"])
    live=bool(sys.argv[1:])
    path=Path(os.environ["SG_RUN"])/"results" if live else ROOT/"results/v7"
    if live:
        receipts(path.parent,GROUPS)
    bag=read(ROOT/"results/v7/corridor_bag.csv")
    assert len(bag)==6
    for t in bag:
        assert t["frames"]==t["paired"]==t["exact_rgbd"]==t["source_time_or_na"]
        assert float(t["max_ms"])<=1.241 and t["camera_info_unique_color"]==t["camera_info_unique_depth"]=="1"
    summary=read(path/"cr_inputs.csv")
    assert len(summary)==3 and len(read(path/"cr_motion.csv"))==42
    orig=read(path/"return_quality_direct.csv")
    fixed={int(t["scene"][-1]):t for t in orig if t["scene"].startswith("lap")and t["arm"]=="joint_empty"}
    for n,x in zip(FOLDS,summary,strict=True):
        parts={b["role"]:int(b["frames"])for b in bag if int(b["fold"])==n}
        assert int(x["fold"])==n and int(x["writes"])==int(x["exact_rgbd"])==(190,196,192)[n-1]
        assert int(x["registered"])+parts["source"]==3474
        assert int(x["queries"])==parts["query"]==int(fixed[n]["views"]) and x["lost"]==fixed[n]["lost"]
    tables={name:check(read(path/(name+".csv")),shape,fixed,name=="cr_writes")for name,shape in NAMES.items()}
    for n in FOLDS:
        for label in ("cr_readout","cr_transfer"):
            assert tables[label][n]["full_map","all"]==tables["cr_camera"][n]["full","all"]
        a=tables["cr_transfer"][n]
        assert a["writes_oracle","all"]["ok10"]==a["map","all"]["valid"]-a["map","zero"]["valid"]
    assert sum(int(q["valid"])for q in fixed.values())==182225898
    print("checked",len(tables),"panels",len(fixed),"folds",sum(len(a)for d in tables.values()for a in d.values()),"strata rows")


if __name__=="__main__":
    main()
