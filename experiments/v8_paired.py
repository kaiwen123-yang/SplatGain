"""Sensitivity of the public means to repeated views and influential sequences."""
import argparse
import csv
import io
from statistics import mean, median
from experiments.v8_check import HERE, index, table

SEEDS = ("11", "29", "47")
OPPONENTS = ("pool", "plain", "outer")
KEYS = ("ok10_pct", "ok2_pct", "miss_pct", "close_pct", "distant_pct", "psnr", "ssim", "lpips")
DOWN = ("miss_pct","close_pct","distant_pct","lpips")


def domain(s):
    if s.startswith("1_"):
        return "TUM"
    if s.startswith(("plant","sfm","cables")):
        return "ETH3D"
    if s.startswith("lap"):
        return "corridor"
    return "scans"


def comparison(src):
    data = index(table(HERE/(src+"_panel.csv")), "scene arm")
    scenes = [s for s,a in data if a=="compact" and domain(s)!="corridor"]
    assert len(scenes)==16 and len(set(scenes))==16
    for alternative in OPPONENTS:
        for key in KEYS:
            # Average within a scene across matched seeds first. No pixel-level tests.
            values = {s:mean(float(data[s,"joint_"+seed][key])-float(data[s,alternative+"_"+seed][key])
                             for seed in SEEDS) for s in scenes}
            domains = {k:mean(v for s,v in values.items() if domain(s)==k) for k in ("TUM","scans","ETH3D")}
            omit = {s:mean(x for t,x in values.items() if t!=s) for s in scenes}
            leave_domain = {d:mean(v for s,v in values.items() if domain(s)!=d) for d in domains}
            direction = -1 if key in DOWN else 1
            yield dict(stage=src,opponent=alternative,metric=key,lower=int(direction<0),
                       mean=mean(values.values()),median=median(values.values()),
                       wins=sum(direction*v>0 for v in values.values()),
                       losses=sum(direction*v<0 for v in values.values()),
                       omit_min=min(omit.values()),omit_max=max(omit.values()),
                       least_without=min(omit,key=omit.get),most_without=max(omit,key=omit.get),
                       domain_mean=mean(domains.values()),**domains,drop_domain_min=min(leave_domain.values()),
                       drop_domain_max=max(leave_domain.values()))


def compute():
    rows = [r for src in ("ray","rendered") for r in comparison(src)]
    buf = io.StringIO()
    writer = csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    dest = HERE/"sensitivity.csv"
    data = compute()
    if parser.parse_args().check:
        assert data == dest.read_text(encoding="utf-8")
    else:
        dest.write_bytes(data.encode())
    print("checked",len(data.splitlines())-1,"paired summaries")
