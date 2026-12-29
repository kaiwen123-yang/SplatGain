"""Result-driven queue for fixed object comparisons, stopping before any external query is decoded."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import fcntl
import pynvml as nv
from experiments.v4_queue import ROOT,sha,atomic
from experiments.v5_summary import verify_group
from experiments.v7_protocol import stages,ACTORS,PLACE,HELD

INPUTS={"G":("owner_fit","ownership","owners"),"H":("comp_fit","competition","compfit"),
        "I":("rest_fit","restoration","restfit")}
BOOK=ROOT/"receipts"
CODE="78b6e990abe0f66e287ddbfe0ab51f5b13ffa5674e64cceefcbdfd7812f69ee1"


def session(name):
    return subprocess.run(["tmux","has-session","-t","=sg7-"+name],
                 stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0


def completed(name):
    flag=BOOK/(name+".exit")
    if flag.exists()and flag.stat().st_size:
        if int(flag.read_text().strip()):
            raise RuntimeError("failed upstream "+name)
        return True
    if session(name):
        return False
    if not flag.exists():
        raise RuntimeError("absent upstream "+name)
    return False


def available(stage):
    if stage=="anchor":
        return True
    family,j=stage.split("_")
    if not completed(family.lower()+"mapping"):
        return False
    group,path,parent=INPUTS[family]
    for kind in ACTORS[family]:
        prefix=group.replace("_fit","_local")if kind=="local"else group
        receipt=BOOK/(prefix+"_"+j+"_"+kind+".json")
        if not receipt.exists():
            if kind=="local":
                raise RuntimeError("missing local model "+stage)
            if completed(parent):
                raise RuntimeError("incomplete model group "+stage)
            return False
        rec=json.loads(receipt.read_text())
        f=path+"/"+kind+"_"+j+"/receipt.json"
        assert rec["exit"]==0 and rec["outputs"][f]==sha(ROOT/f)
    return True


def admission(card):
    # The cap controls useful parallelism. A running process is never killed on elapsed time.
    free=nv.nvmlDeviceGetMemoryInfo(card).free/2**30
    if free>=37:
        return 4
    if free>=26:
        return 3
    if free>=15:
        return 2
    if free>=10:
        return 1
    return 0


def step(card,split,stage):
    assert split in ("validation","evaluation")
    workers=admission(card)
    while not workers:
        time.sleep(8)
        workers=admission(card)
    print("starting",split,stage,workers,flush=True)
    env=dict(os.environ,SG_OBJECT_WORKERS=str(workers))
    subprocess.run([sys.executable,"-B","-m","experiments.v7_object_maps",split,stage],env=env,check=True)
    expected=PLACE if split=="validation"else HELD
    verify_group(ROOT,"registered_"+split+"_"+stage.lower(),len(expected))
    if split=="validation":
        assert stage!="anchor"
        while not admission(card):
            time.sleep(8)
        subprocess.run([sys.executable,"-B","-m","experiments.v7_object_test","validation",stage],env=env,check=True)
        verify_group(ROOT,"calibration_"+stage.lower(),len(PLACE))
    print("verified",split,stage,flush=True)


def run():
    from experiments.v7_object_maps import code,DEST
    assert code()==CODE and not (DEST/"opened.json").exists()
    verify_group(ROOT,"registered_validation_anchor",len(PLACE))
    verify_group(ROOT,"registered_validation_g_11",len(PLACE))
    verify_group(ROOT,"calibration_g_11",len(PLACE))
    nv.nvmlInit()
    card=nv.nvmlDeviceGetHandleByIndex(0)
    marker=BOOK/"registered_campaign.json"
    previous=json.loads(marker.read_text())if marker.exists()else {"success":{},"failed":{}}
    jobs=[(phase,k) for phase in ("validation","evaluation") for k,arms in stages()
                       if phase!="validation"or k not in ("anchor","G_11")]
    success=previous["success"]
    failures={}
    left=[]
    for phase,k in jobs:
        key=phase+"_"+k
        if key in success:
            p=BOOK/("registered_"+key.lower()+".json")
            assert success[key]==sha(p)
            verify_group(ROOT,"registered_"+key.lower(),len(PLACE if phase=="validation"else HELD))
            if phase=="validation":
                verify_group(ROOT,"calibration_"+k.lower(),len(PLACE))
        else:
            left.append((phase,k))
    while left:
        changed=False
        for phase,k in list(left):
            key=phase+"_"+k
            try:
                if not available(k):
                    continue
                assert code()==CODE and not (DEST/"opened.json").exists()
                step(card,phase,k)
                success[key]=sha(BOOK/("registered_"+key.lower()+".json"))
            except Exception as err:
                failures[key]=str(err)
                print("failed",key,err,flush=True)
            atomic(marker,dict(success=success,failed=failures))
            left.remove((phase,k))
            changed=True
            break
        if not changed:
            time.sleep(8)
    nv.nvmlShutdown()
    if failures:
        raise RuntimeError("incomplete registration "+",".join(failures))
    assert len(success)==len(jobs)==18
    subprocess.run([sys.executable,"-B","-m","experiments.v7_object_test","freeze"],check=True)
    print("complete sealed register, evaluation requires its own published commit",flush=True)


if __name__=="__main__":
    os.umask(0o077)
    with (BOOK/"registration.lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
