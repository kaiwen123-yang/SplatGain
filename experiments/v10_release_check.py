"""Verify TUM-only inference files against the v10 research prerelease."""
import argparse
import json
import subprocess

from experiments.v10_weights import TAG,NAMES,HERE
from experiments.v10_audit import rows

REPO="kaiwen123-yang/SplatGain"
REV="58ffe1d11be57ff1fcd2eb5bdcbd983f1ce880bd"


def verify(online=False):
    source=rows(HERE/"weights.csv")
    receipts=rows(HERE/"weight_receipts.csv")
    assert len(receipts)==len(source)==12 and {v["file"]for v in receipts}==set(NAMES)
    assert len({v["asset"]for v in receipts})==12 and len({v["release"]for v in receipts})==1
    before=[v for f in ("v8/public_receipts","v8/contrast_receipts","v9/partition_receipts")
            for v in rows(HERE.parent/(f+".csv"))]
    assert len({v["sha256"]for v in (*before,*receipts)})==120
    for a,b in zip(source,receipts,strict=True):
        assert all(a[k]==b[k] for k in ("file","bytes","tag","sha256"))
        assert b["tag"]==TAG and b["commit"]==REV
        assert b["url"]==f"https://github.com/{REPO}/releases/download/{TAG}/"+b["file"]
        assert int(b["bytes"])==171983414
    if online:
        def get(route):
            return json.loads(subprocess.check_output(["gh","api","repos/"+REPO+"/"+route]))
        r=get("releases/tags/"+TAG)
        assert r["target_commitish"]==REV and not r["draft"] and r["prerelease"]
        assert get("git/ref/tags/"+TAG)["object"]["sha"]==REV
        assets={v["name"]:v for v in get("releases/"+str(r["id"])+"/assets?per_page=100")}
        assert set(assets)==set(NAMES)
        for b in receipts:
            v=assets[b["file"]]
            assert v["state"]=="uploaded" and v["digest"]=="sha256:"+b["sha256"]
            assert str(v["id"])==b["asset"] and str(v["size"])==b["bytes"] and str(r["id"])==b["release"]
            assert b["published_utc"]==r["published_at"] and v["browser_download_url"]==b["url"]
    print("verified 12 v10 models, 120 distinct parameter files overall",
          sum(int(v["bytes"])for v in (*before,*receipts)),"bytes")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser=argparse.ArgumentParser()
    parser.add_argument("--github",action="store_true")
    verify(parser.parse_args().github)
