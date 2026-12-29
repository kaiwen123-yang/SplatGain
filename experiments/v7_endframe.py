"""External resolution fallback audit. Keep the initial full-resolution failures in the primary table."""
import json
import os
import sys
from unittest.mock import patch
from experiments.v7_resolution import HOME,SHAS,inputs,other,v4_read
from experiments.v7_map import ROOT,sha,run,atomic,read,emit,TUM
from experiments.v5_summary import verify_group

SCENE="1_desk2"
OPTIONS=("repeat","no_ba","sensitive","both")
STORE=HOME/"shutdown"


def launch(s,option):
    target=HOME/"full"
    path=STORE/option
    source=target/"repeat0"/"external"/s/"config"
    def configure(raw,K,key):
        if key not in ("okvis2.yaml","se2.yaml"):
            return raw
        loc=source/key
        assert sha(loc)==SHAS["full"][int(key=="se2.yaml")]
        text=loc.read_text()
        if key=="okvis2.yaml":
            if option in ("no_ba","both"):
                assert text.count("do_final_ba: true")==1
                text=text.replace("do_final_ba: true","do_final_ba: false")
            if option in ("sensitive","both"):
                assert text.count("detection_threshold: 8.0")==text.count("absolute_threshold: 5.0")==1
                text=text.replace("detection_threshold: 8.0","detection_threshold: 3.0")
                text=text.replace("absolute_threshold: 5.0","absolute_threshold: 3.0")
        return text
    def sensor(name):
        c,z,k,T,*_=inputs(name,"full")
        return c,z,k,T,None
    with patch.multiple(other,HERE=target,OUT=path,configure=configure,source=sensor):
        other.build(s)
    d=path/"runs"/s
    record=json.loads((d/"receipt.json").read_text())
    log=(d/"stdout.log").read_text(errors="replace")
    assert sha(d/"stdout.log")==record["log"]
    v=dict(option=option,**record,config=sha(path/"external"/s/"config/okvis2.yaml"),
         drops=log.count("SG8 DROP"),stale=int("Dropping stale sensor queues"in log),
         missing_index=int("map::at"in log),tracking=log.count("3d2d tracking lost"))
    atomic(d/"outcome.json",v)
    print(s,option,v["status"],v["paired"],v["valid"],v["drops"])


def evaluate(s,options):
    fields=[]
    for option in options:
        path=STORE/option
        rec=json.loads((path/"runs"/s/"outcome.json").read_text())
        if rec["valid"]:
            with patch.object(other,"OUT",path):
                fields.append((option,other.artifact(s),rec["field"]))
    folder=STORE/"read"/s
    folder.parent.mkdir(exist_ok=True,parents=True)
    rows=v4_read.evaluate(s,fields,folder,"symmetric")if fields else []
    atomic(folder.parent/(s+".json"),rows)


def queue():
    verify_group(ROOT,"resolution",36)
    primary=read(ROOT/"results/resolution_external.csv")
    failure=[t for t in primary if t["valid"]=="0"]
    assert len(failure)==2 and all(t["scene"]==SCENE and t["level"]=="full"and t["paired"]=="77"for t in failure)
    def item(s,k):
        return json.loads((STORE/k/"runs"/s/"outcome.json").read_text())
    def attempt(s,k):
        return set(),"v7_endframe",["run",s,k],[f"resolution/shutdown/{k}/runs/{s}/outcome.json"]
    run("shutdown",{k:attempt(SCENE,k)for k in OPTIONS},1)
    usable=[k for k in OPTIONS if item(SCENE,k)["valid"]]
    store=[item(SCENE,k)for k in OPTIONS]
    if usable:
        # A changed configuration is evaluated on the full cohort, never substituted for only one failure.
        run("shutdown_further",{s+"_"+k:attempt(s,k)for k in usable for s in TUM if s!=SCENE},2)
        store.extend([item(s,k)for k in usable for s in TUM if s!=SCENE])
        tasks={s:(set(),"v7_endframe",["read",s,*usable],[f"resolution/shutdown/read/{s}.json"])for s in TUM}
        run("shutdown_read",tasks,2)
        rows=[q for s in TUM for q in json.loads((STORE/"read"/(s+".json")).read_text())]
        emit.save("shutdown_views",rows)
    emit.save("shutdown",store)


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)==1:
        queue()
    elif sys.argv[1]=="run":
        launch(*sys.argv[2:])
    else:
        evaluate(sys.argv[2],sys.argv[3:])
