"""Frozen and rolled B1 evaluations, retaining per-view states for terminal checks."""
from pathlib import Path
import argparse
import json
import sys
from time import perf_counter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from experiments.b2_evaluate import evaluate
from splatgain.b3.policy import Policy, B3, BASELINES, SOURCE
from splatgain.b3.contribution import measure


def folder(name, work=Path("work")):
    return work/{"bonn":"real","vista":"real","vista_new":"b2/extra","vista_b3":"b3/extra"}[name]


def by_view(results, records):
    views = [r for r in records if r["role"]=="query"]
    for key, row in results.items():
        t = np.asarray(row["per_view"]["10"])
        if not np.array_equal(t.sum(0),row["end"]["10"]["full"]["transitions"]):
            raise ValueError("Unmatched pooled rays")
        n = t.sum((1,2))
        meta = dict(nref=n, poses=np.stack([r["T_wc"] for r in views]),
                    query_ids=np.array([r["id"] for r in views]))
        good = t[:,:,1].sum(1)-t[:,1].sum(1)
        near = t[:,:,0].sum(1)-t[:,0].sum(1)
        row["view_diagnostics"] = {}
        for mode in ("pooled","views","grouped"):
            w, partition = measure(meta,mode)
            row["view_diagnostics"][mode] = dict(correct_pp=float(100*w@good),
                risk_adjusted_pp=float(100*w@(good-.5*near)), groups=partition,
                wins=int((good>0).sum()), losses=int((good<0).sum()))
        print(key, "terminal net",good.sum(),"grouped pp",round(100*w@good,5),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--models", type=Path, default=ROOT/"results/b3/models")
    parser.add_argument("--scenes", choices=tuple(SOURCE),nargs="+",default=list(SOURCE))
    parser.add_argument("--variants", choices=B3+BASELINES,nargs="+",default=list(BASELINES+B3))
    parser.add_argument("--output", type=Path, required=True)
    a=parser.parse_args()
    if a.output.exists():
        parser.error("Choose a fresh output file")
    start=perf_counter()
    d={}
    for scene in a.scenes:
        root=folder(scene,a.work)
        d[scene] = evaluate(root,scene,a.models,a.variants,factory=Policy,view_details=True)
        by_view(d[scene],json.loads((root/scene/"sequence.json").read_text(encoding="utf8"))["frames"])
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x",encoding="utf8") as f:
        json.dump(d,f,allow_nan=False,separators=(",",":"))
        f.write("\n")
    print("Offline evaluation seconds",perf_counter()-start)


if __name__ == "__main__":
    main()
