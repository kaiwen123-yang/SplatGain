"""Independent receipt and byte check of public training-free transfer inputs."""
from hashlib import sha256
import json
from pathlib import Path
import tarfile

from experiments.v3v_transfer_input import POOL, EXPECTED
from experiments.v3h_stream_report import publish
from experiments.v3h_render import digest

PUB = Path(__file__).resolve().parents[1]/"results/v3w"


def verify(s):
    root = POOL / "data"
    info = json.loads((POOL / (s+".json")).read_text())
    name = "rgbd_dataset_freiburg" + s
    package = POOL / (name+".tgz.part")
    assert package.resolve()==package and package.stat().st_size==EXPECTED[s]==info["bytes"]
    assert digest(package)==info["archive_measured_sha256"]
    checked, sizes = set(),0
    audit = sha256()
    with tarfile.open(package,"r:gz") as tar:
        for x in tar:
            assert Path(x.name).parts[0]==name and (x.isfile() or x.isdir())
            p = root/x.name
            assert p.resolve()==p and p.is_relative_to(root/name)
            if x.isdir():
                continue
            assert x.name not in checked and p.stat().st_size == x.size
            with tar.extractfile(x) as f:
                member = sha256()
                for block in iter(lambda:f.read(2**20),b""):
                    member.update(block)
            assert member.hexdigest()==digest(p)
            audit.update(x.name.encode()+b"\0"+member.digest())
            checked.add(x.name)
            sizes += x.size
    assert len(checked) >= info["rgb"]+info["depth"]+3
    return dict(**info,checked_files=len(checked),checked_bytes=sizes,expanded_fingerprint=audit.hexdigest())


if __name__ == "__main__":
    rows = [verify(s) for s in EXPECTED]
    publish(PUB,"input_receipts",rows)
    print(rows)
