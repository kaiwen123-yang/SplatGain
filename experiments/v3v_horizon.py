"""Decision effects and error decomposition, before selecting a final policy."""
from statistics import mean
import csv
from pathlib import Path
from experiments.v3h_stream_report import publish


def summarize():
    root = Path(__file__).resolve().parents[1]/"results/v3v"
    with (root/"decisions.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 320*18*4
    result = []
    for role in ("diagnostic","train"):
        n = 32 if role=="diagnostic" else 288
        for a in sorted({r["arm"] for r in rows}):
            for h in (5,7,11,15):
                for seed in (11,29,47,0):
                    batch = [r for r in rows if r["role"]==role and r["arm"]==a and int(r["h"])==h
                             and (not seed or int(r["seed"])==seed)]
                    assert len(batch)==n*(1 if seed else 3)
                    def average(k):
                        return mean(100*int(r[k])/int(r["valid"]) for r in batch)
                    assert all(int(r["upper"])-int(r["net"])==int(r["gate"])+int(r["ranking"]) for r in batch)
                    result.append(dict(role=role,arm=a,h=h,seed=seed,pairs=len(batch),
                        accepted=sum(r["choice"]!="D" for r in batch),
                        positive=sum(int(r["net"])>0 for r in batch),negative=sum(int(r["net"])<0 for r in batch),
                        **{k+"_pp":average(k) for k in ("net","fixed","harm","upper","ranking","gate")}))
    publish(root,"horizons",result)


if __name__=="__main__":
    summarize()
