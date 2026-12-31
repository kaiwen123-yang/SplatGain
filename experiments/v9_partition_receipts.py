"""Verify the TUM-only parameter files against the source revision and the public release."""
import argparse
import json
import subprocess
from experiments.v9_partition_weights import entries,TAG,HERE,table
from experiments.v8_public_receipts import REPO,PREFIX

FRAME="9ebd4e8e3faefccf120f69ff3f6285ed8855c460"


def verify(online=False):
    models=entries()
    rows=table(HERE/"partition_receipts.csv")
    old=[v for k in ("public","contrast")for v in table(HERE.parent/f"v8/{k}_receipts.csv")]
    assert len(models)==len(rows)==12 and len(old)==96
    assert sum(int(v["bytes"])for v in rows)==2063800968
    assert sum(int(v["bytes"])for v in rows+old)==18431274456
    assert len({v["release"]for v in rows})==len({v["published_utc"]for v in rows})==1
    for name in ("file","asset","sha256","url"):
        assert len({v[name]for v in rows+old})==108
    for r,v in zip(models,rows,strict=True):
        assert all(v[k]==r[k]for k in ("file","tag","sha256","bytes"))
        assert v["tag"]==TAG and v["commit"]==FRAME and v["published_utc"].endswith("Z")
        assert v["url"]==PREFIX+TAG+"/"+r["file"]
    if online:
        def get(route):
            return json.loads(subprocess.check_output(["gh","api","repos/"+REPO+"/"+route]))
        rel=get("releases/tags/"+TAG)
        assert rel["target_commitish"]==FRAME and not rel["draft"]and rel["prerelease"]
        assert get("git/ref/tags/"+TAG)["object"]["sha"]==FRAME
        full=get("releases/"+str(rel["id"])+"/assets?per_page=100")
        assets={k["name"]:k for k in full}
        assert len(assets)==len(full)==len(rows)
        for v in rows:
            q=assets[v["file"]]
            assert q["state"]=="uploaded"and q["digest"]=="sha256:"+v["sha256"]
            assert q["size"]==int(v["bytes"])and q["id"]==int(v["asset"])
            assert q["browser_download_url"]==v["url"]and rel["published_at"]==v["published_utc"]
            assert rel["id"]==int(v["release"])
    print("verified 12 partition networks and 108 unique assets", "on GitHub" if online else "from receipts")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--github",action="store_true")
    verify(p.parse_args().github)
