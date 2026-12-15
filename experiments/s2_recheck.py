"""Additional development-only readout. No access to confirmation observations."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s2_replay import Tiled,FOLDS,OUT,run


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--factorial",action="store_true")
    args = p.parse_args()
    if args.output.exists():
        p.error("choose new path")
    inp = (OUT/("factorial.json" if args.factorial else "retarget.json")).read_bytes()
    plans = json.loads(inp)["clips"]
    if set(plans)!=set(FOLDS):
        raise ValueError("development rooms only")
    old = json.loads((OUT/"replay.json").read_bytes())["clips"]
    backend = Tiled("cuda")
    records = {}
    for key in FOLDS:
        result = run(key,args.work,backend,plans[key])
        for clock in ("arrival","final"):
            for arm,v in result[clock].items():
                if arm in old[key][clock] and v!=old[key][clock][arm]:
                    raise ValueError("baseline changed")
        records[key] = result
    with args.output.open("x",encoding="utf8",newline="") as f:
        json.dump(dict(scope="Post-hoc resolution diagnostic, development only.",
                       decisions=sha256(inp).hexdigest(),clips=records),
                  f,separators=(",",":"),allow_nan=False)
        f.write("\n")
