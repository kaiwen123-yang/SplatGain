"""Make one row per method, room and readout. The controls intentionally repeat by suite."""
import argparse
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]/"results/s3"
ROOMS = ("bonn","vista","vista_new","vista_b3","meeting")
COLUMNS = ("suite","trajectory","room","readout","method","valid","correct10","delta10","pp10",
           "correct5","delta5","pp5","gain","harm","delta_near","delta_far","delta_miss","delta_psnr_db")


def rows(root=ROOT):
    for suite in ("fits","soft","budget","balance","live","committee"):
        online = suite in ("live","committee")
        if not online:
            data = json.loads((root/(suite+"_scores.json")).read_bytes())["clips"]
        for n in (ROOMS if online else ROOMS[:4]):
            if online:
                data = json.loads((root/suite/(n+".json")).read_bytes())["arms"]
            for clock in ("arrival","final"):
                scores = ({k:r[clock] for k,r in data.items()} if online else data[n][clock])
                def extract(v):
                    if not online:
                        return v["total"][:7]
                    a = v["counts"]["10"]
                    c = v["paired"]["10"][1][1]
                    return [*a,v["counts"]["5"][1],a[1]-c,sum(v["paired"]["10"][1])-c]
                ref = extract(scores["keep"])
                valid = sum(ref[:4])
                for k in sorted(scores):
                    a = extract(scores[k])
                    diff = [v-w for v,w in zip(a,ref,strict=True)]
                    if sum(diff[:4]) or diff[1]!=a[5]-a[6]:
                        raise ValueError("inconsistent transition")
                    yield (suite,"tracked" if online else "given",n,clock,k,valid,a[1],diff[1],
                           round(100*diff[1]/valid,7),a[4],diff[4],round(100*diff[4]/valid,7),
                           a[5],a[6],diff[0],diff[2],diff[3],
                           round(scores[k]["psnr_db"]-scores["keep"]["psnr_db"],7))


def export(path):
    with path.open("x",encoding="utf8",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(COLUMNS)
        w.writerows(rows())


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    export(p.parse_args().output)
