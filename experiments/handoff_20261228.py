"""Read this run's tmux, exit and numeric receipts without writing any state."""
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import os
import subprocess

LOCAL=timezone(timedelta(hours=8))
STAGES={
    "packrepeat":("v3bm/repeat/audit.json",),
    "twosystems":("v3bt/direct/audit.json","v3bt/symmetric/audit.json"),
    "scanreads":("v3bx/scores.csv","v3bx/summary.csv"),
    "mixedfit":("v3by/models.csv",),
    "mixedmaps":("v3by/maps.csv","v3by/scores.csv","v3by/paired.csv"),
    "survivalmaps":("v3bz/maps.csv","v3bz/scores.csv","v3bz/summary.csv"),
    "freshposes":("v3bi/inputs.csv","v3bi/tracks.csv"),
    "freshcompare":("v3bi/external.csv","v3bi/models.csv","v3bi/scores.csv","v3bi/paired.csv"),
    "additional":("v3bw/models.csv","v3bw/scores.csv","v3bw/paired.csv"),
    "latermerge":("v3bi/scores.csv","v3bw/paired.csv"),
}
PREFIX=("mixed_build","mixed_score","range_score","fresh_external","fresh_native",
        "fresh_exchange","fresh_score","later_build","later_score")


def live_status(p):
    if not all((p/q).is_dir() for q in ("jobs","queue","results","receipts")):
        raise ValueError("select the experiment root, not its Git checkout")
    state=subprocess.run(["tmux","list-sessions","-F","#{session_name}"],capture_output=True,text=True)
    running=set(state.stdout.splitlines())
    def result(stage):
        f=p/"receipts"/(stage+".exit")
        return int(f.read_text().strip()) if f.is_file() else None
    table={}
    for name,outputs in STAGES.items():
        file=p/"receipts"/(name+".exit")
        code=result(name)
        missed=[a for a in outputs if not (p/"results"/a).is_file() or (p/"results"/a).stat().st_size<30]
        active="sg-af-"+name in running
        if code is None:
            flag="running_or_waiting" if active else "no_receipt_or_session"
        elif code==0 and not missed:
            flag="returned"
        elif name=="additional" and code==4:
            flag="merged" if result("latermerge")==0 and not missed else "check_latermerge"
        else:
            flag="check_log"
        table[name]=dict(status=flag,code=code,missing=missed,
                 ended=datetime.fromtimestamp(file.stat().st_mtime,LOCAL).isoformat(timespec="seconds")
                 if file.exists() else None)
    batches={}
    for label in PREFIX:
        paths=sorted((p/"queue").glob(label+"_*.log"))
        done=failed=0
        for f in paths:
            rc=f.with_suffix(".exit")
            if rc.is_file():
                val=rc.read_text().strip()
                done+=int(val=="0")
                failed+=int(val!="0")
        batches[label]=dict(started=len(paths),done=done,nonzero=failed)
    return dict(time=datetime.now(LOCAL).isoformat(timespec="seconds"),stages=table,batches=batches,
       mixed_fields=len(list((p/"mixed_action/delivery").glob("*/*/*/field.sg16"))),
       primary_tables=len(list((p/"second_external/replay").glob("*/scores/*/*/views.csv"))),
       secondary_tables=len(list((p/"transfer_extra/replay").glob("*/scores/*/*/views.csv"))))


def verify_closed(p,status):
    from experiments import v3bi_audit as eth,v3by_audit as routed,v3bz_audit as optical
    base=p/"results"
    eth.ROOT,eth.FIRST,eth.NEXT=base,base/"v3bi",base/"v3bw"
    routed.ROOT,routed.OLD=base/"v3by",base/"v3bl"
    optical.ROOT=base/"v3bz"
    tests=(("freshposes",lambda:dict(verified_inputs=len(eth.inputs()))),
           ("survivalmaps",optical.audit),("mixedfit",routed.training),("mixedmaps",routed.deliveries),
           ("freshcompare",lambda:eth.check(True)),("latermerge",lambda:eth.check(False)))
    for name,call in tests:
        if status["stages"][name]["status"]=="returned":
            result=call()
            print("checked",name,{k:v for k,v in result.items() if isinstance(v,int)},flush=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("verification needs Python assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=os.environ.get("SG_RUN"))
    parser.add_argument("--verify",action="store_true",help="also recompute completed panels")
    opts=parser.parse_args()
    if not opts.root:
        parser.error("source the experiment environment or specify --root")
    root=opts.root.resolve()
    snapshot=live_status(root)
    print(json.dumps(snapshot,indent=2,ensure_ascii=False),flush=True)
    if opts.verify:
        verify_closed(root,snapshot)
