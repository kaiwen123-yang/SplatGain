"""Compare constrained and unconstrained updates against a common extended-field baseline."""
import os
import argparse
import json
from pathlib import Path
from experiments.v7_results import PUBLIC,read,sha,verify_group,COR

STAGE="spread_protect"
SCENES=tuple(COR)
ARMS=("base","full","coverage","ten","up","down","peaks","raised","lowered")
LOOKUP={a:(STAGE,a)for a in ARMS}
LOOKUP["original"]=("spread","joint_empty")
LOOKUP["delivered"]=("spread","guard")


def check(d,root):
    actions=read(d/f"{STAGE}_actions.csv")
    scores=read(d/f"{STAGE}.csv")
    data={(t["mode"],t["scene"],t["arm"]):t for t in scores}
    updates={(t["mode"],t["scene"],t["arm"]):t for t in actions}
    reference={(t["mode"],t["scene"],t["arm"]):t for t in read(d/"loss_cross.csv")}
    assert len(data)==len(scores)==6*len(LOOKUP)and len(updates)==len(actions)==6*len(ARMS)
    if root:
        verify_group(root,STAGE,12)
        for part,items in (("",scores),("_actions",actions)):
            assert items==[q for m in ("direct","prior")for s in SCENES for q in read(d/f"{STAGE}{part}_{m}_{s}.csv")]
    for m in ("direct","prior"):
        for s in SCENES:
            if root:
                from splatgain.v7_lock import opacity
                from splatgain.v7_barrier import replace_opacity
                import numpy as np
                folder=root/STAGE/m/"maps"/s
                recorded=json.loads((folder/"sealed.json").read_text())
                assert tuple(t["arm"]for t in recorded)==ARMS
                assert all(sha(folder/(q["arm"]+".sgx"))==q["field"]for q in recorded)
                fields={a:(folder/(a+".sgx")).read_bytes()for a in ARMS}
                x=opacity(fields["base"]);y=opacity(fields["full"])
                for a,blob in fields.items():
                    z=opacity(blob)
                    assert replace_opacity(fields["base"],z)==blob
                    if a in ("coverage","ten"):
                        assert ((z>=np.minimum(x,y))&(z<=np.maximum(x,y))).all()
            for a,key in (("original","before"),("delivered","guard72")):
                assert all(data[m,s,a][k]==reference[m,s,key][k]for k in ("ok2","ok10","miss","close","valid","views"))
            base=data[m,s,"base"]
            for a in LOOKUP:
                q=data[m,s,a]
                assert q["valid"]==base["valid"]
                assert int(q["fix"])-int(q["harm"])==int(q["ok10"])-int(base["ok10"])
                assert int(q["new_miss"])-int(q["reduced_miss"])==int(q["miss"])-int(base["miss"])
                assert int(q["new_close"])-int(q["reduced_close"])==int(q["close"])-int(base["close"])
        for a in LOOKUP:
            def total(k,v=a):
                return sum(int(data[m,s,v][k])for s in SCENES)
            print(m,a,*[total(key)-total(key,"base")for key in ("ok10","ok2","miss","close")],
                  *[total(k)for k in ("fix","harm","new_miss","new_close")],
                  sum(int(updates[m,s,a]["volume"])for s in SCENES)if a in ARMS else "NA")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--live",action="store_true")
    arg=cli.parse_args()
    root=Path(os.environ["SG_RUN"])if arg.live else None
    check(root/"results"if root else PUBLIC,root)
