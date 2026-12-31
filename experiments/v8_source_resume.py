"""Finish the three interrupted public downloads without repeating the three completed transfers."""
import hashlib
import json
import os
import sys
import time
from experiments.v4_queue import ROOT,run,sha
from experiments.v4_controls import save
from experiments.v8_prospective import SOURCE,SCENES,LENGTHS,prepare,folder

PAUSED=("1_floor","1_plant","2_pioneer_360")


def check(s):
    staged=SOURCE/(folder(s).name+".tgz.part")
    assert not staged.is_symlink() and staged.stat().st_size==LENGTHS[s]
    if s in PAUSED:
        marker,=[r for r in json.loads((ROOT/"receipts/public_route_switch.json").read_text())if r["scene"]==s]
        with staged.open("rb")as f:
            assert hashlib.sha256(f.read(marker["bytes"])).hexdigest()==marker["sha256"]
    with staged.open("rb")as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def queue():
    r=ROOT/"receipts"
    previous=json.loads((r/"prospective_data.json").read_text())
    assert set(previous["failed"])==set(PAUSED) and set(previous["done"])==set(SCENES)-set(PAUSED)
    assert all((r/(name+".exit")).read_text().strip()=="1"for name in
               ("prospective_data","prospective_input","prospective_maps"))
    for s,h in previous["done"].items():
        child=r/f"prospective_data_{s}.json"
        assert sha(child)==h
        assert json.loads(child.read_text())["outputs"]["prospective/source/"+s+".json"]==sha(SOURCE/(s+".json"))
    for k in PAUSED:
        log,=(ROOT/"log").glob(f"prospective_data_{k}_*.failure")
        evidence=json.loads(log.read_text())
        assert evidence["exit"]==-2 and sha(log.with_suffix(".log"))==evidence["log_sha"]
        assert evidence["inputs"]["command"][-2:]==["experiments.v8_prospective",k]
    jobs={s:(set(),"v8_source_resume",[s],[f"prospective/source/{s}.json"]) for s in PAUSED}
    run("source_resume",jobs,3)
    rows=[]
    for s in SCENES:
        item=json.loads((SOURCE/(s+".json")).read_text())
        assert item["bytes"]==LENGTHS[s] and check(s)==item["archive_measured_sha256"]
        rows.append({k:v for k,v in item.items()if k!="url"})
    save("prospective_data",rows)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        key,=sys.argv[1:]
        assert key in PAUSED
        path=SOURCE/(folder(key).name+".tgz.part")
        while path.stat().st_size<LENGTHS[key]:
            time.sleep(5)
        check(key)
        prepare(key)
    else:
        queue()
