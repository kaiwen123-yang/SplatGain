"""Six cached rooms and one staged, pre-registered room. Never include image data in receipts."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
from urllib.parse import quote

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.s1_metric_data import cache, BASE, TREE
from experiments.s1_video_audit import CLIPS
from splatgain.real import vista
from splatgain.real.sequence import Sequence, digest

OUT = ROOT/"results"/"s2"
FOLDS = tuple(CLIPS)
ROOMS = {**CLIPS, "meeting":"s1/metric/meetingroom/bee", "lobby":"s1/metric/lobby",
         "office":"s2/office"}


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf8",newline="") as stream:
        json.dump(data,stream,ensure_ascii=False,allow_nan=False,sort_keys=True,indent=2)
        stream.write("\n")


def pin(data):
    return sha256(json.dumps(data,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def office_index(folder, download):
    attempts = []
    for obj in ("dog","dragon","dragonfly","flamingo"):
        name = "office/"+obj+"_office"
        root = folder/"index"/obj
        urls = {p:BASE+name+"/"+p for p in vista.META}
        urls.update({"tree_"+p+".json":TREE+name+"/data/"+p+"?limit=1000" for p in vista.FIELDS.values()})
        with ThreadPoolExecutor(max_workers=4) as pool:
            data = dict(zip(urls,pool.map(lambda p:cache(root/p,urls[p],download),urls),strict=True))
        index = {f["path"]:f for k,v in data.items() if k.startswith("tree_") for f in json.loads(v)}
        with (root/"frames.csv").open(encoding="utf8",newline="") as f:
            stamps = [x["wallclock_iso"] for x in csv.DictReader(f)]
        poses = np.loadtxt(root/"CameraTrajectory.txt",max_rows=24,ndmin=2)
        K = np.load(root/"data/intrinsics.npy",allow_pickle=False)
        items = {"map":{},"query":{}}
        missing, rows = [],[]
        for i,(_,stamp,T) in enumerate(vista.match_frames(stamps,poses)):
            role = "query" if i%4==3 else "map"
            d = dict(id=f"{i+1:04d}",role=role,K=K.tolist(),T_wc=T.tolist(),
                     timestamp=round(float(poses[i,0]-poses[0,0]),6))
            for k in (("rgb","depth") if role=="map" else ("rgb","reference","mask")):
                rel = "data/"+vista.FIELDS[k]+"/"+stamp+".png"
                d[k] = rel.replace(":","_")
                asset = index.get(name+"/"+rel)
                if asset is None:
                    missing.append([d["id"],k])
                else:
                    items[role][rel] = [asset["size"],asset["lfs"]["oid"]]
            d["depth_scale" if role=="map" else "reference_scale"] = 1000. if role=="map" else 256.
            rows.append(d)
        size = sum(x[0] for subset in items.values() for x in subset.values())
        accepted = len(rows)==24 and not missing and size<=16_000_000
        attempts.append(dict(name=name,size=size,missing=missing,accepted=accepted,
                             metadata={k:sha256(data[k]).hexdigest() for k in vista.META},
                             map=pin(items["map"]),query=pin(items["query"])))
        if accepted:
            manifest = dict(name="office",scene=name,revision=vista.REV,frames=rows,
                            reference_kind="registered_object_scan_with_fused_background")
            return attempts,manifest,items
    return attempts,None,None


def office(work,download,query=False):
    folder = work/ROOMS["office"]
    attempts,manifest,items = office_index(folder,download)
    if manifest is None:
        return dict(attempts=attempts,accepted=False)
    if query:
        existing = json.loads((OUT/"split.json").read_bytes())["office"]
        if existing["attempts"]!=attempts or not (OUT/"decisions.json").is_file():
            raise ValueError("pin office assets and decisions before opening the holdout")
        locked = json.loads((OUT/"decisions.json").read_bytes())["clips"]["office"]
        if locked["manifest"]!=existing["manifest"] or len(locked["events"])!=6:
            raise ValueError("incomplete decision lock")
    path = folder/"sequence.json"
    if not path.exists():
        write(path,manifest)
    if json.loads(path.read_bytes())!=manifest:
        raise ValueError("office manifest changed")
    role = "query" if query else "map"
    def fetch(pair):
        rel,(size,h) = pair
        body = cache(folder/rel.replace(":","_"),BASE+manifest["scene"]+"/"+quote(rel),download,h)
        if len(body)!=size:
            raise ValueError("asset size mismatch")
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch,items[role].items()))
    return dict(attempts=attempts,manifest=sha256(path.read_bytes()).hexdigest(),accepted=True,
                role=role,count=len(items[role]),bytes=sum(x[0] for x in items[role].values()))


def inventory(work):
    from experiments.s1_metric import read_frames
    data = {}
    seen = set()
    for name,folder in ROOMS.items():
        if name=="office":
            continue
        path = work/folder/"sequence.json"
        seq = Sequence(path,1)
        if name in FOLDS:
            expected = json.loads((ROOT/"results/s1/hires.json").read_bytes())["clips"][name]["manifest"]
            missing = {}
        else:
            report = "metric_held" if name=="lobby" else "metric_room_held"
            rec = json.loads((ROOT/"results/s1"/(report+".json")).read_bytes())["input"]
            expected,missing = rec["sequence_sha256"],rec["missing"]
        if seq.sha!=expected or [r["role"] for r in seq.info["frames"]]!=["map","map","map","query"]*len(seq.queries):
            raise ValueError("different registered input")
        rows = {}
        for role in ("map","query"):
            frames = (read_frames(path.parent,dict(missing=missing),role=="query",1) if missing
                      else (seq.mapping() if role=="map" else seq.scoring()))
            good = 0
            hashes = []
            for f in frames:
                if f.size!=(480,640) or not np.isfinite(f.depth).all():
                    raise ValueError("bad input")
                if "rgb" not in missing.get(f.uid,[]):
                    h = digest(f.rgb)
                    if h in seen:
                        raise ValueError("repeated RGB content")
                    seen.add(h)
                hashes.append(f.fingerprint)
                good += int(((f.depth>=.12)&(f.depth<=8.) if role=="map" else f.depth>0).sum())
            rows[role] = dict(n=len(frames), valid=good,total=len(frames)*640*480,
                              digest=pin(hashes),start=frames[0].uid,end=frames[-1].uid)
        data[name] = dict(manifest=seq.sha,missing=missing,**rows)
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--download",action="store_true")
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--open-query",action="store_true")
    args = p.parse_args()
    if args.output.exists():
        p.error("choose a fresh file")
    if args.open_query:
        result = dict(office=office(args.work,args.download,True),
                      decisions=sha256((OUT/"decisions.json").read_bytes()).hexdigest())
    else:
        with ThreadPoolExecutor(2) as pool:
            new = pool.submit(office,args.work,args.download)
            result = dict(protocol="b2523cd",folds={k:[n for n in FOLDS if n!=k] for k in FOLDS},
                          transfer=["meeting"],quality_only=["lobby"],confirmation=["office"],
                          unopened=["stairs","outdoor"],clips=inventory(args.work),office=new.result())
    write(args.output,result)
    print("office",result["office"])


if __name__=="__main__":
    main()
