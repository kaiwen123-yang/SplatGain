"""Decompose the 38 natural S8 comparisons. Only compare paired counts."""
from argparse import ArgumentParser
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.s9_report import ROOMS, read, save, SUPPORT


def audit(source):
    out = []
    for room in ROOMS:
        def table(tag):
            rows = [r for r in read(source/f"{tag}_{room}.csv") if r.get("case","0")=="0"]
            index = {(r["query"],r["arm"],r.get("clock","arrival")):r for r in rows}
            if len(index)!=len(rows) or any(r["room"]!=room for r in rows):
                raise ValueError("inconsistent keys")
            return index
        single, repeated, joint, fresh = map(table, ("single","repeated","joint","reassociate"))
        queries = sorted({q for q,_,_ in joint})
        for q in queries:
            s = {a:v for (i,a,c),v in single.items() if q==i}
            j = {a:v for (i,a,c),v in joint.items() if q==i}
            f = {a:v for (i,a,c),v in fresh.items() if q==i}
            r = {(a,c):v for (i,a,c),v in repeated.items() if q==i}
            ctrl = j["standard"]
            for row in [*s.values(),*j.values(),*f.values(),*r.values()]:
                if any(row[k]!=ctrl[k] for k in (*SUPPORT,"step")):
                    raise ValueError("different view support")
            if ctrl["state"]!=r["standard","arrival"]["state"] or (
                s["standard"]["state"]!=r["standard","final"]["state"]):
                raise ValueError("baseline changed")
            for a,v in f.items():
                if v["original"]!=j[a]["state"] or v["frozen"]!=j[a]["frozen"]:
                    raise ValueError("different source of reassociation")
            if q==queries[-1] and s["branch"]["state"] != s["reset"]["state"]:
                raise ValueError("handoff affected a case without a successor")
            b, seq = j["branch"], j["sequential"]
            row = dict(room=room, query=q, step=b["step"], rays=b["all_rays"],
                       has_future=int(q!=queries[-1]), switch=int(b["action"]!=seq["action"]),
                       identical_refresh=int(f["branch"]["state"]==f["sequential"]["state"]),
                       candidates=int(b["available0"])+int(b["available1"]),
                       outside=int(b["outside"]), normal_m=b["x6"], log_scale=b["x7"])
            for cm in (10,5,2):
                def d(x,y):
                    return int(x[f"all_ok{cm}"])-int(y[f"all_ok{cm}"])
                cont = d(j["locked"],seq)
                birth = d(j["swap"],seq)
                data = dict(continuous=cont, births=birth, interaction=d(b,seq)-cont-birth,
                            branch_seq=d(b,seq), refresh_branch_seq=d(f["branch"],f["sequential"]),
                            refresh_pose=d(f["pose"],ctrl), refresh_branch=d(f["branch"],ctrl),
                            single_handoff=d(s["branch"],s["reset"]),
                            early=d(r["branch","arrival"],r["standard","arrival"]),
                            late=d(r["branch","final"],r["standard","final"]))
                row.update({k+str(cm):v for k,v in data.items()})
            out.append(row)
    if len(out)!=38:
        raise ValueError("missing natural cases")
    return out


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=ROOT/"results/s8")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    save(args.output, audit(args.source))
