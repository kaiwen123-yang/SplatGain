"""Raw-pipeline quality sweep. No timings from this contended pass are isolated speed claims."""
import sys
import os
import json
import subprocess
import time
from unittest.mock import patch
import pynvml as nv
from experiments.v7_map import ROOT,TUM,sha,read,run,emit,atomic
from experiments.v7_effects import model
from experiments.v3ad_sensor import source_folder
from experiments.v7_service_clock import TRACKER,SEED
from experiments.v5_summary import verify_group
from experiments import v4_read
from splatgain.v7_stream import checked_stream
from splatgain.v5_wire import decode

STORE=ROOT/"deploy_panel"
KINDS={"G":"ownership","H":"competition","I":"restoration"}
# Family, model, grid width, tiles, published B initialization, execution, one-sided update.
SETTINGS={
  "h_low":("H","joint",160,2,False,"graph",True),
  "g_low":("G","joint",160,2,False,"graph",True),
  "i_low":("I","joint",160,2,False,"graph",True),
  "i_pool":("I","pooled",160,2,False,"graph",True),
  "i_outer":("I","outer",160,2,False,"graph",True),
  "i_low_static":("I","joint",160,2,False,"static",True),
  "i_middle":("I","joint",320,2,False,"graph",True),
  "i_full":("I","joint",640,2,False,"graph",True),
  "i_eight":("I","joint",640,8,False,"graph",True),
  "i_scalar":("I","joint",640,8,False,"graph",False),
  "i_anchor":("I","joint",640,8,True,"graph",True),
  "i_anchor_pool":("I","pooled",640,8,True,"graph",True),
  "i_anchor_outer":("I","outer",640,8,True,"graph",True)}


def command(name,folder,order,overlap=False):
    family,kind,width,tiles,anchor,engine,axis=SETTINGS[name]
    net=ROOT/KINDS[family]/f"{kind}_11"
    r=json.loads((net/"receipt.json").read_text())
    assert r["steps"]==9600 and r["weights"]==sha(net/"net.pt")and r["kind"]==kind
    cmd=[sys.executable,"-B","-m","splatgain.v7_live","--input",*(source_folder(s,4)for s in order),
         "--output",folder,"--build-root",ROOT,"--family",family,"--kind",kind,"--weights",net/"net.pt",
         "--sha256",r["weights"],"--width",str(width),"--windows",str(tiles),"--engine",engine]
    if anchor:
        a,=read(ROOT/"results/inference.csv")
        cmd.extend(["--anchor",ROOT/"inference"/a["file"],"--anchor-sha256",a["sha256"]])
    if not axis:
        cmd.append("--scalar")
    if overlap:
        cmd.append("--pipeline")
    return cmd


def validate(name,folder,order,overlap=False):
    family,kind,width,tiles,anchor,engine,axis=SETTINGS[name]
    runinfo=json.loads((folder/"session.json").read_text())
    assert runinfo["family"]==family and runinfo["kind"]==kind and runinfo["width"]==width
    assert runinfo["tracker"]==TRACKER and runinfo["mapper"]==SEED
    assert runinfo["mode"]==("overlap"if overlap else "serial")
    assert runinfo["model"]==sha(ROOT/KINDS[family]/f"{kind}_11/net.pt")
    assert runinfo["engine"]==engine and runinfo["directional"]==axis
    assert runinfo["anchor"]==(read(ROOT/"results/inference.csv")[0]["sha256"]if anchor else "none")
    prior={r["scene"]:r for r in read(ROOT/"results/stream_serial.csv")}
    rows=[]
    for i,(s,t)in enumerate(zip(order,runinfo["records"],strict=True)):
        path=folder/f"{i:04d}"
        record=prior[s]
        assert t==json.loads((path/"result.json").read_text())
        assert t["index"]==i and t["windows"]==tiles and t["mapping_width"]==width
        assert t["writes"]==t["scheduled"]==int(record["writes"])
        assert t["ray_count"]==tiles*256*t["writes"]
        assert t["model"]==runinfo["model"]
        assert sha(path/"seed.sg16")==t["initial"]
        assert t["field"]==sha(path/"field.sgx")and t["bytes"]==(path/"field.sgx").stat().st_size
        assert t["points"]==len(decode((path/"field.sgx").read_bytes()))
        source=path/"tracker/mav0"
        ref=ROOT/"quiet/0/protected"/s/"tracker/mav0"
        assert t["sensor"]==record["sensor"]==checked_stream(source/"coarse.bin",t["writes"])
        assert t["registration"]==record["registration"]==sha(path/"tracker/registration.csv")
        assert t["camera"]==record["camera"]==sha(source/"gt_trajectory.csv")
        assert all(sha(source/a)==sha(ref/a)for a in ("fine.bin","links.f64","rgb0/data.csv","depth0/data.csv"))
        rows.append(dict(scene=s,arm=name,family=family,kind=kind,anchor=runinfo["anchor"],
               engine=engine,directional=int(axis),load_s=runinfo["load_s"],internal_s=runinfo["process_s"],**t))
    return rows


def test(name):
    folder=STORE/name
    STORE.mkdir(exist_ok=True)
    if not (folder/"session.json").exists():
        nv.nvmlInit()
        card=nv.nvmlDeviceGetHandleByIndex(0)
        required=(19000 if SETTINGS[name][2]==640 else 11000)*1024**2
        while nv.nvmlDeviceGetMemoryInfo(card).free<required:
            time.sleep(7)
        nv.nvmlShutdown()
        cmd=command(name,folder,TUM)
        with (STORE/(name+".log")).open("xb")as output:
            subprocess.run(cmd,stdout=output,stderr=output,check=True)
    result=validate(name,folder,TUM)
    emit.save("deploy_"+name,result)


def assess(s):
    series=[]
    for tag in SETTINGS:
        t,=[row for row in read(ROOT/"results"/f"deploy_{tag}.csv")if row["scene"]==s]
        p=STORE/tag/f"{int(t['index']):04d}"/"field.sgx"
        series.append((tag,p,t["field"]))
    with patch.object(v4_read,"unpack",decode):
        values=v4_read.evaluate(s,series,STORE/"views"/s,"symmetric")
    emit.save("deploy_quality_"+s,values)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        key=sys.argv[1]
        (assess if key in TUM else test)(key)
    else:
        verify_group(ROOT,"stream_test",6)
        for name in sorted({(v[0],v[1]) for v in SETTINGS.values()}):
            model(name[0])[0].verify(name[1],11)
        tasks={f"map_{i:02d}":(set(),"v7_live_panel",[tag],[f"results/deploy_{tag}.csv",
                 f"deploy_panel/{tag}/session.json"])for i,tag in enumerate(SETTINGS)}
        deps=set(tasks)
        tasks.update({"score_"+s:(deps,"v7_live_panel",[s],[f"results/deploy_quality_{s}.csv"])for s in TUM})
        run("deploy_panel",tasks,1)
        emit.save("deployed_fields",[r for tag in SETTINGS for r in read(ROOT/"results"/f"deploy_{tag}.csv")])
        emit.save("deployed_maps",[r for s in TUM for r in read(ROOT/"results"/f"deploy_quality_{s}.csv")])
