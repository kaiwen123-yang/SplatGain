"""Aggregate TUM debugging receipts without mixing RGB support or time axes."""
from argparse import ArgumentParser
from pathlib import Path
import sys
from math import log10, fsum

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.s9_report import read, save


def pool(rows):
    def total(k):
        return fsum(float(r[k]) for r in rows)
    rays = int(total("all_rays"))
    if not rows or rays<=0 or total("channels")<3*rays:
        raise ValueError("invalid support")
    out = dict(views=len(rows),rays=rays,psnr_db=10*log10(total("channels")/total("sse")),
               depth_valid_psnr_db=10*log10(3*rays/total("all_sse")))
    for key in ("ok10","ok5","ok2","near","miss"):
        out[key+"_pct"] = 100*total("all_"+key)/rays
    if "hit" in rows[0]:
        if total("hit")+total("all_miss")!=rays:
            raise ValueError("invalid hit denominator")
        out["l1_hit_m"] = total("abs_depth_m")/total("hit") if total("hit") else ""
    return out


def legacy():
    data = [r for p in sorted((ROOT/"results/s8").glob("repeated_*.csv"))
            for r in read(p) if r["arm"]=="standard"]
    return [dict(clock=c,**pool([r for r in data if r["clock"]==c])) for c in ("arrival","final")]


def aggregate(source, scene):
    rows,tracks = [],[]
    for mode in ("0","40","kf"):
        folder = source/f"{scene}_{mode}"
        info, = read(folder/"metrics.csv")
        if (info["sequence"]!="rgbd_dataset_freiburg1_"+scene
                or info["holdout"]!=("0" if mode=="0" else "40")
                or info.get("interval","0")!=("8" if mode=="kf" else "0")):
            raise ValueError("unexpected trajectory")
        tracks.append(dict(**{**info,"interval":info.get("interval",0),"links":info.get("links",0)}))
    n = int(tracks[0]["pairs"])
    expected = list(range(39,n,40))
    check = {}
    for mode in ("supplied","40_map","kf_map"):
        path = source/f"{scene}_{mode}"
        frames, data = read(path/"frames.csv"),read(path/"scores.csv")
        if [int(r["index"]) for r in frames]!=list(range(0,n,8)) or len(data)!=2*len(expected):
            raise ValueError("incomplete map timeline")
        count = sum(int(r["integrated"]) for r in frames)
        for clock in ("arrival","final"):
            block = [r for r in data if r["clock"]==clock]
            if [int(r["index"]) for r in block]!=expected:
                raise ValueError("incomplete held-out timeline")
            for r in block:
                support = tuple(r[k] for k in ("rgb_time","all_rays","channels","edge_rays"))
                if check.setdefault(r["index"],support)!=support:
                    raise ValueError("different query")
                if clock=="arrival" and float(r["rgb_time"])<=float(r["last_map_time"]):
                    raise ValueError("late map packet")
            rows.append(dict(scene=scene,mode={"40_map":"adjacent","kf_map":"keyframe8"}.get(mode,mode),
                             clock=clock,attempts=len(frames),integrated=count,
                             last_points=frames[-1]["points"],**pool(block)))
    return tracks,rows


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("scenes",nargs="+",choices=("xyz","desk"))
    a = p.parse_args()
    tables = [aggregate(a.source,s) for s in a.scenes]
    for i,name in enumerate(("tracking","mapping")):
        save(a.folder/(name+".csv"),[r for item in tables for r in item[i]])
    save(a.folder/"s8_control.csv",legacy())
