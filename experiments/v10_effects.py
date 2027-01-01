"""Compare the same scenes and same seeds on real delivered maps, keeping sources apart."""
import argparse
import io
import csv
from itertools import product
from statistics import mean
from experiments.v10_audit import (DEV,TUM,SYNTH,LAPS,SEEDS,READERS,HOME,rows,validate,values)
from experiments.v10_report import NAMES

GROUPS=dict(fr1=TUM,clean=SYNTH[::2],noise=SYNTH[1::2],corridor=LAPS)
CONTROLS="base plain analytic mute pool outer fixed wrong reverse equal no_adjust".split()
LOWER={"close","miss","distant","lpips"}


def compare(lookup):
    for b,m,ref in product(("held","query"),READERS,CONTROLS):
        def delta(s,n):
            def val(name):
                return values(lookup[s,b,m,name])
            q=val(f"joint_{n}")
            p=val(ref if ref in ("base","analytic")else f"{ref}_{n}")
            return {k:q[k]-p[k]for k in NAMES}
        data={(s,n):delta(s,n)for s,n in product(DEV,SEEDS)}
        for group,scenes in GROUPS.items():
            def win(x,k):
                return x[k]<0 if k in LOWER else x[k]>0
            def qualifies(x):
                return all(x[k]==0 or win(x,k) for k in NAMES if k!="distant")
            sample=[data[s,n]for s,n in product(scenes,SEEDS)]
            # First average repeats within each recording. Six adjacent windows
            # or three corridor folds are not independent site replications.
            by_site={s:{k:mean(data[s,n][k] for n in SEEDS) for k in NAMES}for s in scenes}
            for k in NAMES:
                drop=[mean(by_site[s][k] for s in scenes if s!=omit)for omit in scenes]
                per_seed=[mean(data[s,n][k] for s in scenes) for n in SEEDS]
                yield dict(subset=b,reader=m,reference=ref,group=group,metric=k,
                    pairs=len(sample),joint_pass=sum(map(qualifies,sample)),better=sum(win(x,k) for x in sample),
                    worse=sum(not win(x,k) and x[k]!=0 for x in sample),
                    delta=mean(t[k] for t in by_site.values()),drop_low=min(drop),drop_high=max(drop),
                    seed_low=min(per_seed),seed_high=max(per_seed))


def main(check):
    data=list(compare(validate("Read",rows(HOME/"Read_quality.csv"))))
    assert len(data)==1760
    stream=io.StringIO()
    writer=csv.DictWriter(stream,fieldnames=list(data[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    dest=HOME/"effects.csv"
    if check:
        assert dest.read_bytes()==stream.getvalue().encode()
    else:
        dest.write_bytes(stream.getvalue().encode())
    for x in data:
        if x["subset"]=="query" and x["reader"]=="expected" and x["reference"]=="base" and x["metric"]=="r7_hit":
            print(x["group"],x["pairs"],x["better"],x["joint_pass"])


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    main(p.parse_args().check)
