"""Keep every external failure. Never accept a partial clock or silently tune an outcome."""
from pathlib import Path
from unittest.mock import patch
import os
import sys
import re
import subprocess
import cv2
from experiments.eth_external import ROOT,PUB,FILES,VIEWS,stage,baseline,read,publish,digest

VARIANTS = ("primary","no_ba","low")


def folder(mode,variant):
    assert mode in VIEWS and variant in VARIANTS
    return ROOT/mode if variant=="primary" else ROOT/variant/mode


def invoke(s,mode,variant):
    root = folder(mode,variant)
    d = root/"external"/s
    log = d/"goRun/run.log"
    result = d/"verified.csv"
    def configuration(data,env,name,where):
        names,meta = stage(data,env,name,where)
        conf = where/"config/okvis2.yaml"
        original = conf.read_text()
        if variant!="primary":
            assert original.count("do_final_ba: true")==1
            original = original.replace("do_final_ba: true","do_final_ba: false")
        if variant=="low":
            assert original.count("detection_threshold: 8.0")==original.count("absolute_threshold: 5.0")==1
            original = original.replace("detection_threshold: 8.0","detection_threshold: 3.0")
            original = original.replace("absolute_threshold: 5.0","absolute_threshold: 3.0")
            meta["detection"] = 3
        conf.write_text(original)
        meta["config"] = digest(conf)
        return names,meta
    if not log.is_file():
        with patch.object(baseline,"stage",configuration):
            try:
                baseline.run(root,Path(os.environ["GOENV"]),s)
            except (subprocess.CalledProcessError,ValueError) as e:
                if not log.exists():
                    raise
                print("unaccepted",s,mode,variant,type(e).__name__,flush=True)
    raw = log.read_text(errors="replace")
    x = read(d/"mav0/rgb0/data.csv")
    expected = [(int(r["#timestamp [ns]"]),int(r["#timestamp [ns]"])) for r in x]
    integrated = [(int(t),int(u)) for t,u in re.findall(r"SG8 RETURN (\d+) (\d+)",raw)]
    ok = (result.exists() and integrated==expected and "Processing complete." in raw and
          "20/20" in raw and "SG8 DROP" not in raw and "GS integration failed" not in raw)
    data, = read(ROOT/mode/"reports"/(s+".csv"))
    metadata = dict(scene=s,mode=mode,variant=variant,writes=len(expected),integrated=len(integrated),
                dropped=raw.count("SG8 DROP"),init_warnings=raw.count("cannot initialise"),
                failure_map_at=int("map::at" in raw),accepted=int(ok),log=digest(log),
                config=digest(d/"config/okvis2.yaml"),mapping=digest(d/"config/se2.yaml"),points="",sha="")
    if ok:
        r, = read(result)
        assert r["binary"]==baseline.BINARY and r["sensor"]==data["sensor"] and r["track"]==data["track"]
        ply, = (d/"goRun/gs/merged").glob("*/point_cloud.ply")
        assert r["sha"]==digest(ply) and r["global20"]=="1" and r["config"]==metadata["config"]
        metadata.update(points=r["points"],sha=r["sha"])
    print("external attempt",s,mode,variant,len(expected),len(integrated),ok,flush=True)
    return metadata


def run(s,mode):
    assert s in FILES and mode in VIEWS
    attempts = []
    for variant in VARIANTS:
        attempts.append(invoke(s,mode,variant))
        if attempts[-1]["accepted"]:
            break
    publish(PUB,s+"_"+mode+"_attempts",attempts)


if __name__=="__main__":
    cv2.setNumThreads(1)
    run(sys.argv[1],sys.argv[2])
