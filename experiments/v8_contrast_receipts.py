"""Reconcile the later 27 public NPZ objects with signed-in release and prior model inventories."""
import argparse
import json
import subprocess

from experiments.v8_check import HERE,table
from experiments.v8_public_receipts import REPO,PREFIX
from experiments.v8_contrast_weights import entries,TAG

FRAME="abe91b3aa624175ce82bd2bbb9fed9e0dd0a6293"


def verify(online=False):
    source=entries()
    rows=table(HERE/"contrast_receipts.csv")
    previous=table(HERE/"public_receipts.csv")
    assert len(rows)==len(source)==27 and len(previous)==69
    assert sum(int(v["bytes"])for v in rows)==4603755960
    assert sum(int(v["bytes"])for v in rows+previous)==16367473488
    for k in ("file","asset","sha256","url"):
        assert len(set(v[k]for v in previous+rows))==96
    assert len({row["release"] for row in rows})==len({row["published_utc"]for row in rows})==1
    for x,v in zip(source,rows,strict=True):
        assert all(v[k]==x[k]for k in ("file","tag","sha256","bytes"))
        assert v["tag"]==TAG and v["commit"]==FRAME and v["published_utc"].endswith("Z")
        assert v["url"]==PREFIX+TAG+"/"+x["file"]
    if online:
        def api(route):
            return json.loads(subprocess.check_output(["gh","api","repos/"+REPO+"/"+route]))
        release=api("releases/tags/"+TAG)
        assert not release["draft"] and release["prerelease"] and release["target_commitish"]==FRAME
        assert api("git/ref/tags/"+TAG)["object"]["sha"]==FRAME
        assets=api("releases/"+str(release["id"])+"/assets?per_page=100")
        files={v["name"]:v for v in assets}
        assert len(files)==len(assets)==27
        for v in rows:
            data=files[v["file"]]
            assert data["digest"]=="sha256:"+v["sha256"] and data["state"]=="uploaded"
            assert int(v["bytes"])==data["size"]and int(v["asset"])==data["id"]
            assert data["browser_download_url"]==v["url"]
            assert int(v["release"])==release["id"] and v["published_utc"]==release["published_at"]
    print("verified 27 contrast weights and 96 distinct public objects","GitHub"if online else"local")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--github",action="store_true")
    verify(p.parse_args().github)
