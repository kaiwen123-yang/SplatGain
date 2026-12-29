"""Fixed new self-tracking RGB-D sequences; build and score are separate."""
import hashlib
import json
import os
import sys
from unittest.mock import patch

from experiments.v4_queue import ROOT,run
from experiments.v4_controls import save
from experiments import v3v_transfer_input as download

EXPECTED={"2_flowerbouquet":1692779102,"3_structure_texture_far":520806553,"3_teddy":1245298463}
POOL=ROOT/"new_tum"


def folder(s):
    return POOL/"data"/("rgbd_dataset_freiburg"+s)


def transfer(s):
    with patch.multiple(download,POOL=POOL,EXPECTED=EXPECTED):
        download.fetch(s)
    rec=json.loads((POOL/(s+".json")).read_text())
    assert rec["bytes"]==EXPECTED[s]
    with (POOL/("rgbd_dataset_freiburg"+s+".tgz.part")).open("rb")as f:
        assert rec["archive_measured_sha256"]==hashlib.file_digest(f,"sha256").hexdigest()


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        transfer(sys.argv[1])
    else:
        run("public",{s:(set(),"v7_public",[s],[f"new_tum/{s}.json"])for s in EXPECTED},3)
        rows=[json.loads((POOL/(s+".json")).read_text()) for s in EXPECTED]
        save("public_tum",[{k:v for k,v in r.items()if k!="url"}for r in rows])
