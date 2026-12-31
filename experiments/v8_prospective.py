"""Six new public TUM recordings. Acquisition reads manifests, never decodes query pixels."""
import json
import os
import sys
from unittest.mock import patch
from experiments.v4_queue import ROOT,run,sha
from experiments.v4_controls import save
from experiments import v7_public

LENGTHS={"1_plant":695620135,"1_floor":734599281,"2_pioneer_360":660816325,
         "2_pioneer_slam2":1183281970,"3_large_cabinet":497551823,"3_structure_notexture_near":432202427}
SCENES=tuple(LENGTHS)
STUDY=ROOT/"prospective"
SOURCE=STUDY/"source"


def folder(s):
    if s not in SCENES:
        raise ValueError("unregistered public sequence")
    return SOURCE/"data"/("rgbd_dataset_freiburg"+s)


def prepare(s):
    assert s in SCENES
    SOURCE.mkdir(parents=True,exist_ok=True)
    with patch.multiple(v7_public,POOL=SOURCE,EXPECTED=LENGTHS):
        v7_public.transfer(s)
    rec=json.loads((SOURCE/(s+".json")).read_text())
    assert rec["scene"]==s and rec["bytes"]==LENGTHS[s]
    assert all((folder(s)/v).is_file()for v in ("rgb.txt","depth.txt","groundtruth.txt"))


def queue():
    jobs={s:(set(),"v8_prospective",[s],[f"prospective/source/{s}.json"])for s in SCENES}
    run("prospective_data",jobs,3)
    rows=[]
    for s in SCENES:
        rec=json.loads((SOURCE/(s+".json")).read_text())
        assert rec["scene"]==s and rec["bytes"]==LENGTHS[s]
        assert sha(SOURCE/(folder(s).name+".tgz.part"))==rec["archive_measured_sha256"]
        rows.append({k:v for k,v in rec.items()if k!="url"})
    save("prospective_data",rows)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        prepare(sys.argv[1])
    else:
        queue()
