"""Stage two extra public RGB-D trajectories for transfer. Do not read scoring images here."""
from hashlib import sha256
from pathlib import Path
import csv
import json
import os
import subprocess
import tarfile
import tempfile
import sys

from splatgain.v3.tum import pairs

EXPECTED = {"3_cabinet":507027217, "2_pioneer_slam3":1438276880}
POOL = Path(os.environ["BASE"])/"transfer"


def fetch(s):
    size = EXPECTED[s]
    name = "rgbd_dataset_freiburg" + s
    url = f"https://cvg.cit.tum.de/rgbd/dataset/freiburg{s[0]}/{name}.tgz"
    dst = POOL/"data"/name
    dst.parent.mkdir(exist_ok=True, parents=True)
    receipt = POOL/(s+".json")
    if receipt.exists() and dst.is_dir():
        saved = json.loads(receipt.read_text())
        assert saved["bytes"] == size and saved["url"] == url
        print(saved)
        return
    archive = POOL/(name+".tgz.part")
    if not archive.exists() or archive.stat().st_size < size:
        subprocess.run(["curl","-fsSL","--proto","=https","--proto-redir","=https",
                        "--retry","5","--retry-all-errors","--connect-timeout","20","-C","-",
                        "-o",str(archive),url],check=True)
    if archive.stat().st_size != size:
        raise ValueError("unexpected archive length")
    h = sha256()
    with archive.open("rb") as blob:
        for b in iter(lambda:blob.read(2**20),b""):
            h.update(b)
    if not dst.exists():
        with tempfile.TemporaryDirectory(dir=POOL) as tmp:
            paths = set()
            with tarfile.open(archive,"r:gz") as tar:
                for member in tar:
                    relative = Path(member.name)
                    if not ((member.isfile() or member.isdir()) and relative.parts[0]==name
                            and ".." not in relative.parts and relative not in paths):
                        raise ValueError("unexpected archive member")
                    paths.add(relative)
                    tar.extract(member,tmp,filter="data")
            (Path(tmp)/name).rename(dst)
    entries, info = pairs(dst)
    for _,_,item in entries:
        fields = json.loads(item)
        for modality in ("rgb","depth"):
            assert (dst / fields[modality]).is_file()
    assert (dst/"groundtruth.txt").is_file()
    row = dict(scene=s, url=url, bytes=size, archive_measured_sha256=h.hexdigest(), **info)
    receipt.write_text(json.dumps(row))
    print(row)


if __name__=="__main__":
    fetch(sys.argv[1])
