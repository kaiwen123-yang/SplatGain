"""Process-bounded cold four-recording measurements of the new inference endpoint."""
import json
import os
from pathlib import Path
import sys
import fcntl
from unittest.mock import patch
import pynvml as nv
from experiments import v7_cycle as external,v7_live_panel as deployed,v4_read
from experiments.v7_service_clock import profile,TRACKER,SEED
from experiments.v7_map import ROOT,TUM,sha,read,run,atomic,emit
from experiments.v5_summary import verify_group
from splatgain.v5_wire import decode

STORE=ROOT/"live_comparison"
ARMS=("go","i_low","i_full","i_anchor")


def field(tag,j,s,i):
    p=STORE/str(j)/tag
    return external.artifact(p/s,"go")if tag=="go"else p/f"{i:04d}/field.sgx"


def trial(card,tag,j,position):
    order=TUM[j:]+TUM[:j]
    folder=STORE/str(j)/tag
    folder.parent.mkdir(exist_ok=True,parents=True)
    identity=folder.parent/(tag+".json")
    if identity.exists():
        prior=json.loads(identity.read_text())
        assert len(prior)==len(order)
        assert all(r["map_id"]==sha(field(tag,j,s,i))for i,(r,s)in enumerate(zip(prior,order,strict=True)))
        return prior
    if tag=="go":
        folder.mkdir()
        cmd=[sys.executable,"-B","-m","experiments.v7_live_clock","external",str(j)]
    else:
        cmd=deployed.command(tag,folder,order,True)
    summary=profile(cmd,folder.parent/(tag+".log"),nv,card)
    if tag=="go":
        rows=json.loads((folder/"time.json").read_text())
        assert [t["scene"]for t in rows]==list(order)
    else:
        rows=deployed.validate(tag,folder,order,True)
    results=[]
    for i,(s,t)in enumerate(zip(order,rows,strict=True)):
        if tag=="go":
            info=external.review(folder/s,"go",s)
            values=dict(model="none",width=160,engine="external",windows=0,anchor="none",capture_s=0.,network_s=0.)
        else:
            info=dict(sensor=t["sensor"],camera=t["camera"],writes=t["writes"],points=t["points"],
                   inner_s=0.,map_id=t["field"],size=t["bytes"])
            values=dict(model=t["model"],width=t["mapping_width"],engine=t["engine"],
                   windows=t["windows"],anchor=t["anchor"],capture_s=t["capture_s"],network_s=t["network_s"])
        assert sha(field(tag,j,s,i))==info["map_id"]
        results.append(dict(scene=s,arm=tag,rep=j,block=position,slot=i,track_s=t["track_s"],
                            map_s=t["map_s"],ready_s=t["ready_s"],**info,**values,**summary))
    atomic(identity,results)
    print(tag,j,round(summary["process_s"],4),summary["foreign"],summary["unknown"],flush=True)
    return results


def measure():
    from experiments.v3x_clock import BINARY
    from experiments.v3af_clock import PARAMS,CONFIG
    assert sha(Path(os.environ["GOENV"])/"equal/okvis2x_app_synchronous")==BINARY
    assert all(sha(external.BASE/"gopanel/retain/external"/s/"config"/CONFIG)==PARAMS for s in TUM)
    assert sha(ROOT/"stream_native/track")==TRACKER and sha(ROOT/"stream_native/seed.so")==SEED
    nv.nvmlInit()
    card=nv.nvmlDeviceGetHandleByIndex(0)
    rows=[]
    for j in range(4):
        for i,tag in enumerate(ARMS[j:]+ARMS[:j]):
            rows.extend(trial(card,tag,j,i))
    nv.nvmlShutdown()
    emit.save("live_time",rows)


def score(s):
    lines=[r for r in read(ROOT/"results/live_time.csv")if r["scene"]==s]
    assert len(lines)==16
    tasks=[(q["arm"]+"_"+q["rep"],field(q["arm"],int(q["rep"]),s,int(q["slot"])),q["map_id"])for q in lines]
    with patch.object(v4_read,"unpack",decode):
        records=v4_read.evaluate(s,tasks,STORE/"views"/s,"symmetric")
    emit.save("live_view_"+s,records)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        role=sys.argv[1]
        if role=="time":
            with (ROOT/"log/meter.lock").open("a")as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                measure()
        elif role=="external":
            external.OUT=STORE
            external.worker("go",int(sys.argv[2]))
        else:
            assert role in TUM
            score(role)
    else:
        verify_group(ROOT,"deploy_panel",17)
        tasks={"time":(set(),"v7_live_clock",["time"],["results/live_time.csv"])}
        tasks.update({s:({"time"},"v7_live_clock",[s],[f"results/live_view_{s}.csv"])for s in TUM})
        run("live_compare",tasks,4)
        emit.save("live_quality",[r for s in TUM for r in read(ROOT/"results"/("live_view_"+s+".csv"))])
