"""Map from registered raw RGB-D with no pre-seeded field, sealed optical controls and a fixed tracker."""
import os
import sys
import json
import subprocess
from experiments.v4_queue import ROOT,run,sha
from experiments.v4_sources import read,TUM
from experiments.v4_controls import save
from experiments.v3ad_sensor import source_folder
from experiments.v7_service_clock import TRACKER
from experiments.v5_summary import verify_group
from splatgain.v7_stream import checked_stream
from splatgain.v3x_compact import unpack

STORE=ROOT/"k_system"
NATIVE=ROOT/"k_native"
BINARY="5f4070e04abb3c3a35cd725d9ac66345daa1b92452e4945a6a5ca80da2874ca9"
ARMS={"joint6":("joint",6,.85),"joint4":("joint",4,.85),"pooled6":("pooled",6,.85),
      "outer6":("outer",6,.85),"both6":("both",6,.85),"retained6":("retained",6,.85)}
ORDER=("joint","pooled","outer","both","retained")


def export(kind):
    row,=[q for q in read(ROOT/"results/k_native_export_11.csv")if q["kind"]==kind]
    return row


def command(scene,tag,path):
    kind,steps,gain=ARMS[tag]
    weights=NATIVE/f"{kind}_11.sgk"
    model=export(kind)
    assert sha(weights)==model["file"]and sha(NATIVE/"kmap")==BINARY
    assert sha(ROOT/"stream_native/track")==TRACKER
    return [sys.executable,"-B","-m","splatgain.v7_k_stream","--input",source_folder(scene,4),"--dest",path,
            "--tracker",ROOT/"stream_native/track","--mapper",NATIVE/"kmap","--weights",weights,
            "--model-id",model["file"],"--threads","20","--steps",str(steps),"--gain",str(gain)]


def verify(s,arm,folder):
    model,steps,gain=ARMS[arm]
    q=export(model)
    r=json.loads((folder/"result.json").read_text())
    front=json.loads((folder/"front.log").read_text())
    fixed,=[t for t in read(ROOT/"results/stream_serial.csv")if t["scene"]==s]
    src=folder/"tracker/mav0"
    assert r["sensor"]==fixed["sensor"]==checked_stream(src/"coarse.bin",r["writes"])
    assert r["camera"]==fixed["camera"]==sha(src/"gt_trajectory.csv")
    assert r["registration"]==fixed["registration"]==sha(folder/"tracker/registration.csv")
    assert r["views"]==r["writes"]==front["scheduled"]==front["writes"]==int(fixed["writes"])
    assert r["tracker"]==TRACKER and r["binary"]==BINARY and r["kind"]==ORDER.index(model)and r["seed"]==11
    assert r["steps"]==steps and r["gain"]==gain and r["threads"]==20
    assert r["model"]==q["file"]and r["source"]==q["model"]
    assert sha(folder/"field.sg16")==r["map_id"]and sha(folder/"seed.sg16")==r["initial"]
    before=unpack((folder/"seed.sg16").read_bytes())
    after=unpack((folder/"field.sg16").read_bytes())
    assert len(before)==r["n"]and len(after)==r["n"]+r["born"]==r["final"]
    assert int((after[:len(before),10]<before[:,10]).sum())==r["reduced"]
    assert int((after[:len(before),10]>before[:,10]).sum())==r["increased"]
    assert r["reduced"]+r["increased"]+r["born"]>0
    return dict(scene=s,arm=arm,**r)


def produce(s,arm):
    dest=STORE/arm/s
    dest.parent.mkdir(exist_ok=True,parents=True)
    if not (dest/"result.json").exists():
        subprocess.run(command(s,arm,dest),check=True)
    save(f"k_system_{arm}_{s}",[verify(s,arm,dest)])


def evaluate(s):
    from experiments.v4_read import evaluate
    paths=[]
    for tag in ARMS:
        r=verify(s,tag,STORE/tag/s)
        paths.extend([(tag,STORE/tag/s/"field.sg16",r["map_id"]),(tag+"_before",STORE/tag/s/"seed.sg16",r["initial"])])
    save(f"k_system_scores_{s}",evaluate(s,paths,STORE/"views"/s,"symmetric"))


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        s=sys.argv[1]
        assert s in TUM
        if len(sys.argv)>2:
            produce(s,sys.argv[2])
        else:
            evaluate(s)
    else:
        verify_group(ROOT,"k_forward_11",5)
        items={a+"_"+s:(set(),"v7_k_stream",[s,a],[f"results/k_system_{a}_{s}.csv",f"k_system/{a}/{s}/result.json"])
               for a in ARMS for s in TUM}
        all_maps=set(items)
        for s in TUM:
            items["read_"+s]=(all_maps,"v7_k_stream",[s],[f"results/k_system_scores_{s}.csv"])
        run("k_system",items,2)
        save("k_system",[r for a in ARMS for s in TUM for r in read(ROOT/f"results/k_system_{a}_{s}.csv")])
        save("k_system_scores",[r for s in TUM for r in read(ROOT/f"results/k_system_scores_{s}.csv")])
