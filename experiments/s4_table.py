"""Build a unified CSV for fixed-trajectory, live and deadline evaluations."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]/"results/s4"
ROOMS = ("bonn","vista","vista_new","vista_b3","meeting")
FIXED = {"graph":"scores","layers":"layers_scores","links":"links_scores"}
DEADLINE = {"timing":"deadline","direct":"direct_deadline","periodic":"periodic_deadline",
            "bounded":"bounded_deadline"}
COLUMNS = ("suite","trajectory","room","readout","method","valid","correct10","delta10",
           "delta_pp10","correct5","delta5","delta_pp5","delta_near","delta_far","delta_miss",
           "delta_psnr_db","period_ms","repeat","latest_on_time")


def full(suite,n,clock,scores,fixed):
    def unpack(r):
        if fixed:
            return r["total"][:5]
        return [*r["counts"]["10"],r["counts"]["5"][1]]
    baseline = unpack(scores["keep"])
    valid = sum(baseline[:4])
    for k,r in sorted(scores.items()):
        a = unpack(r)
        d = [x-y for x,y in zip(a,baseline,strict=True)]
        if sum(d[:4]):
            raise ValueError("reference support drift")
        yield (suite,"given" if fixed else "tracked",n,clock,k,valid,a[1],d[1],
               round(100*d[1]/valid,7),a[4],d[4],round(100*d[4]/valid,7),d[0],d[2],d[3],
               round(r["psnr_db"]-scores["keep"]["psnr_db"],7),"","","")


def rows(root=ROOT):
    for suite,filename in FIXED.items():
        data = json.loads((root/(filename+".json")).read_bytes())["clips"]
        for n in ROOMS[:4]:
            for clock in ("arrival","final"):
                yield from full(suite,n,clock,data[n][clock],True)
    for suite in ("timing","replicas","split","routes","direct","periodic","bounded"):
        if suite in DEADLINE:
            deadline = json.loads((root/(DEADLINE[suite]+".json")).read_bytes())["clips"]
        for n in ROOMS:
            arms = json.loads((root/suite/(n+".json")).read_bytes())["arms"]
            for clock in ("arrival","final"):
                yield from full(suite,n,clock,{k:v[clock] for k,v in arms.items()},False)
            if suite not in DEADLINE:
                continue
            valid = sum(arms["keep"]["arrival"]["counts"]["10"])
            control = deadline[n]["arms"]["keep"]
            for k,trials in sorted(deadline[n]["arms"].items()):
                for rep,trial in enumerate(trials):
                    for p in ("100","150"):
                        r = trial[p]
                        u,v = r["correct"]
                        c,d = control[rep][p]["correct"]
                        ready = sum(f==3*i+2 for i,f in enumerate(r["latest"]))
                        yield (suite,"tracked",n,"deadline",k,valid,u,u-c,round(100*(u-c)/valid,7),
                               v,v-d,round(100*(v-d)/valid,7),"","","","",int(p),rep+1,ready)


def save(path):
    with path.open("x",encoding="utf8",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(COLUMNS)
        w.writerows(rows())


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    save(p.parse_args().output)
