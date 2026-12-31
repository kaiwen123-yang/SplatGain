"""Check the timeline of the trajectory rendering against the original paired records."""
from hashlib import sha256
from pathlib import Path
import argparse
from experiments.v8_check import HERE,table,index
from experiments.v8_cost_check import TUM


def verify(path=None):
    entries=table(HERE/"tour_scenes.csv")
    summary,=table(HERE/"tour.csv")
    fps=int(summary["fps"])
    assert fps==24 and int(summary["frames"])==2040 and int(summary["moving"])==1775
    assert int(summary["frames"])==fps*float(summary["seconds"])
    assert tuple(v["scene"]for v in entries)==TUM
    timing=index(table(HERE/"validation.csv"),"scene arm rep")
    scores=index(table(HERE/"validation_score.csv"),"scene arm")
    cursor=5*fps
    for v in entries:
        name=v["scene"]
        assert int(v["first"])==cursor and v["rep"]=="1"
        cursor+=int(v["frames"])
        assert cursor==int(v["end"]) and float(v["max_step_deg"])<5.
        for arm in ("go","odds"):
            t=timing[name,arm,"1"]
            assert int(t["foreign"])==int(t["unknown"])==0
            assert t["writes"]==v["writes"] and t["camera"]==timing[name,"odds","1"]["camera"]
            row=scores[name,arm+"_1"]
            assert row["views"]==v["queries"] and row["ok10"]==v[arm+"_ok10"] and row["valid"]==v["valid"]
    assert cursor+6*fps==int(summary["frames"])
    assert sum(int(r["writes"])for r in entries)==418 and sum(int(r["queries"])for r in entries)==81
    if path:
        with Path(path).open("rb")as f:
            h=sha256()
            while buf:=f.read(1<<20):
                h.update(buf)
        assert h.hexdigest()==summary["sha256"]and Path(path).stat().st_size==int(summary["bytes"])
    print(summary["name"],"timeline verified",len(entries),"sequences",summary["frames"],"frames")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--file",type=Path)
    verify(p.parse_args().file)
