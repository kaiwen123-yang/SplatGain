"""Check the local release ledger, and optionally ask GitHub for final metadata without fetching the models."""
import argparse
from collections import Counter
import json
import subprocess
from experiments.v8_check import HERE,table

REPO="kaiwen123-yang/SplatGain"
PREFIX="https://github.com/"+REPO+"/releases/download/"
TAGS={"iros-v8-20261231":("b79b1f857b389ad0211f6cd3de514b6dc128a795",1),
      "iros-v8-protected-20261231":("4ed714a8418fb71572120179d59ed3185c7a514a",1),
      "iros-v8-controls-20261231":("15664494c87cedbac19c40b2b1013a9e93cfbfff",67)}


def verify(online=False):
    src=table(HERE/"public_weights.csv")
    rows=table(HERE/"public_receipts.csv")
    assert len(rows)==len(src)==len({r["asset"] for r in rows})==len({r["file"] for r in rows})==69
    assert Counter(r["tag"] for r in rows)=={tag:v[1] for tag,v in TAGS.items()}
    assert Counter(r["group"] for r in src)=={"ray_learn":12,"refit":12,"residual_fit":24,"joint_pose":21}
    assert sum(int(r["bytes"]) for r in rows)==11763717528
    assert len({r["sha256"] for r in rows})==69
    for a,b in zip(src,rows,strict=True):
        assert all(a[k]==b[k] for k in ("file","tag","bytes","sha256"))
        assert b["url"]==PREFIX+b["tag"]+"/"+b["file"] and len(b["sha256"])==64
        assert TAGS[b["tag"]][0]==b["commit"] and b["published_utc"].endswith("Z")
    if online:
        def api(path):
            return json.loads(subprocess.check_output(["gh","api","repos/"+REPO+"/"+path]))
        for tag,(sha,number) in TAGS.items():
            meta=api("releases/tags/"+tag)
            assert meta["prerelease"] and not meta["draft"] and meta["target_commitish"]==sha
            assert api("git/ref/tags/"+tag)["object"]["sha"]==sha
            files=api("releases/"+str(meta["id"])+"/assets?per_page=100")
            data={x["name"]:x for x in files}
            assert len(files)==len(data)==number
            for r in rows:
                if r["tag"]!=tag:
                    continue
                x=data[r["file"]]
                assert x["state"]=="uploaded" and x["size"]==int(r["bytes"])
                assert meta["published_at"]==r["published_utc"] and str(meta["id"])==r["release"]
                assert str(x["id"])==r["asset"] and x["browser_download_url"]==r["url"]
                assert x["digest"]=="sha256:"+r["sha256"]
    print("verified",len(rows),"public weight records","GitHub" if online else "local")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--github",action="store_true")
    verify(p.parse_args().github)
