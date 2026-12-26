"""Use the independently exported GS pose log, not the input file as evidence of actual use."""
import os
from pathlib import Path
from experiments.eth_audit import compare
from experiments.v3h_stream_report import publish,read

BASE=Path(os.environ["BASE"])
PUB=Path(__file__).resolve().parents[1]/"results/v3z"


def table():
    entries = []
    for domain in ("run","smooth","aligned","transfer","recovered","dense_fit/depth","dense_fit/joint",
                   "dense_fit/planar","dense_fit/planar_fit"):
        for p in sorted((BASE/domain/"external").glob("*/verified.csv")):
            entries.append((domain,"",p.parent.name,p.parent,p.parent))
    for group in ("shared","separate"):
        for p in sorted((BASE/"bench"/group).glob("r*/*/go/verified.csv")):
            entries.append((group,p.parents[2].name,p.parents[1].name,
                            BASE/"smooth/external"/p.parents[1].name,p.parent))
    assert len(entries)==55
    results = []
    for domain,r,s,source,dest in entries:
        check = compare(source/"mav0/gt_trajectory.csv",dest/"goRun/gt_trajectory.csv-gs.csv")
        meta, = read(dest/"verified.csv")
        assert check["rows"]==int(meta["writes"]) and check["max_m"]<1.e-6 and check["max_rad"]<1.e-6
        results.append(dict(domain=domain,repetition=r,scene=s,**check,model=meta["sha"]))
    publish(PUB,"integrator_poses",results)
    print(len(results),sum(q["rows"] for q in results),max(q["max_m"] for q in results),
          max(q["max_rad"] for q in results))


if __name__=="__main__":
    table()
