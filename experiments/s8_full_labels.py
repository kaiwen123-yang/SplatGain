"""Convert complete-grid mapping-frame scores to the same vote API as S8-C."""
from argparse import ArgumentParser
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.s8_joint import ROOMS, write


def prepare(source, grid, folder):
    with (source/"struct_labels.csv").open(encoding="utf8") as f:
        order = list(csv.DictReader(f))
    for name in ROOMS:
        with (grid/f"grid_{name}.csv").open(encoding="utf8") as f:
            labels = {x["frozen"]:x for x in csv.DictReader(f)}
        rows = []
        for x in order:
            if x["room"]!=name:
                continue
            future = int(x["future"])
            if future:
                y = labels.pop(x["frozen"])
                if any(x[k]!=y[k] for k in ("room","step","case")):
                    raise ValueError("wrong supervision")
                scores = [int(y[f"score{i}"]) for i in range(4)]
                best = [s==max(scores) for s in scores]
                if sum(best)==4:
                    best = [False]*4
                for j,selected in enumerate(best):
                    x[f"score{j}"] = scores[j]
                    x[f"vote{j}"] = int(selected)/max(1,sum(best))
                # The old low-resolution valid-ray count is not a full-grid denominator.
                x.pop("rays")
            else:
                x.pop("rays")
            rows.append(x)
        if labels or len(rows)!=48:
            raise ValueError("expected all six windows and eight conditions per room")
        write(folder/"labels"/f"{name}.csv",rows)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=ROOT/"results/s8")
    parser.add_argument("--grid",type=Path,default=ROOT/"results/s8")
    parser.add_argument("--folder",type=Path,required=True)
    a = parser.parse_args()
    prepare(a.source,a.grid,a.folder)
