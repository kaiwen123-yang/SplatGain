"""Audit the three input conditions, feedback suppression and all four outputs."""
import os
from pathlib import Path
import argparse
import math
from experiments.v7_results import read,verify_group,PUBLIC
from experiments.v7_protocol import PLACE


def check(d,root):
    rows=read(d/"k_equations.csv")
    expected=[(s,v,i,r,t)for s in PLACE for v in ("real","motion","mixed")for i in (1,7,14)
              for r in (.25,2.)for t in (1,0)]
    assert expected==[(q["scene"],q["condition"],int(q["frame"]),float(q["scale"]),int(q["deleted"]))for q in rows]
    if root:
        verify_group(root,"k_equations",4)
        assert rows==[q for s in PLACE for q in read(d/f"k_equations_{s}.csv")]
    for k in ("message","old","birth","pose"):
        for q in rows:
            worst,avg,normalized=(float(q[k+suffix])for suffix in ("","_avg","_rel"))
            assert 0<=avg<=worst<.001 and 0<=normalized<=worst and math.isfinite(worst)
        print(k,max(float(t[k])for t in rows),max(float(t[k+"_rel"])for t in rows))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--live",action="store_true")
    opt=cli.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    check(root/"results"if root else PUBLIC,root)
