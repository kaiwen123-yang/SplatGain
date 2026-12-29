"""Fixed new self-tracking RGB-D sequences; build and score are separate."""
import hashlib
import json
import os
import sys
import time
from unittest.mock import patch

from experiments.v4_queue import ROOT,run
from experiments.v4_controls import save
from experiments import v3v_transfer_input as download

EXPECTED={"2_flowerbouquet":1692779102,"3_structure_texture_far":520806553,"3_teddy":1245298463}
POOL=ROOT/"new_tum"


def folder(s):
    return POOL/"data"/("rgbd_dataset_freiburg"+s)


def complete_archive(s):
    """Resume complete HTTP ranges. A broken connection cannot truncate previous bytes."""
    import requests
    POOL.mkdir(exist_ok=True)
    total=EXPECTED[s]
    path=POOL/("rgbd_dataset_freiburg"+s+".tgz.part")
    url=f"https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg{s[0]}/rgbd_dataset_freiburg{s}.tgz"
    if path.exists() and path.stat().st_size==total:
        return
    with requests.Session()as http:
        etag=None
        def read_part(start,end):
            nonlocal etag
            for j in range(8):
                try:
                    with http.get(url,headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"},
                                  timeout=(20,60),stream=True)as res:
                        res.raise_for_status()
                        if res.status_code!=206 or res.headers.get("Content-Range")!=f"bytes {start}-{end}/{total}":
                            raise ValueError("wrong range response")
                        if etag is None:
                            etag=res.headers.get("ETag")
                        assert etag and etag==res.headers.get("ETag")
                        block=res.content
                        if len(block)==end-start+1:
                            return block
                except requests.RequestException as e:
                    print(type(e).__name__,start,end)
                time.sleep(min(2**j,30))
            raise OSError("range transfer failed")
        pos=path.stat().st_size if path.exists() else 0
        assert 0<=pos<total
        if pos:
            with path.open("rb")as f:
                for start in sorted({0,pos//2,max(0,pos-65536)}):
                    end=min(pos-1,start+65535)
                    f.seek(start)
                    assert f.read(end-start+1)==read_part(start,end)
        with path.open("ab")as f:
            while pos<total:
                end=min(pos+16*1024**2,total)-1
                block=read_part(pos,end)
                assert f.tell()==pos and path.stat().st_size==pos
                f.write(block)
                f.flush()
                pos=end+1
                print(s,pos,total)


def transfer(s):
    complete_archive(s)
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
        run("source7",{s:(set(),"v7_public",[s],[f"new_tum/{s}.json"])for s in EXPECTED},3)
        rows=[json.loads((POOL/(s+".json")).read_text()) for s in EXPECTED]
        save("public_tum",[{k:v for k,v in r.items()if k!="url"}for r in rows])
