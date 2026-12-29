"""Natural motion check for the exact graph. Preserve the fourth model as a repeated control."""
import os
import sys
from functools import partial
from unittest.mock import patch
from experiments import v7_mocap as protocol,v7_offers as offers
from experiments.v7_graph import restore
from experiments.v7_value import restore as value
from experiments.v7_equal import bank
from experiments.v7_map import run,ROOT,read,emit,source,TUM
from experiments.v5_summary import verify_group

TAG="motion2"
MODELS=dict(fourth=protocol.material,value=value,graph=partial(restore,"graph"),scaled=partial(restore,"scaled"))
ORIGINAL=protocol.acquire
SAVE=emit.save


def capture(s):
    b,T=ORIGINAL(s)
    c,z,k,P,_=source(s,"direct") if s in TUM else protocol.transfer(s)
    assert len(P)==len(T)
    b["offer"],b["eligible"]=offers.compute(b,c,z,k,offers.pose(b),*bank(b))
    b["offer"]=b["offer"].half().float()
    return b,T


def save(name,rows):
    assert name.startswith("mocap_")
    SAVE(TAG+"_"+name[6:],rows)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        with patch.multiple(protocol,MODELS=MODELS,DEST=ROOT/TAG,acquire=capture),patch.object(emit,"save",save):
            {"predict":protocol.predict,"assess":protocol.assess}[sys.argv[1]](sys.argv[2])
    else:
        for group in ("graph","scaled","value","material"):
            verify_group(ROOT,group,26)
        tasks={s:(set(),"v7_motion2",["predict",s],[f"{TAG}/{s}/seal.json",f"{TAG}/{s}/poses.npz"])for s in protocol.COHORT}
        deps=set(tasks)
        for s in protocol.COHORT:
            tasks["measure_"+s]=(deps,"v7_motion2",["assess",s],[f"results/{TAG}_{s}.csv"])
        run(TAG,tasks,2)
        SAVE(TAG,[q for s in protocol.COHORT for q in read(ROOT/"results"/f"{TAG}_{s}.csv")])
