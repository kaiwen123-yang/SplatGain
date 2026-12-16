"""Build the image-free S8 paired view dashboard from checksummed public CSVs."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROOMS = dict(bonn="Bonn 纸箱",vista="桌面小物体",vista_new="走廊恐龙",vista_b3="厨房自行车",meeting="会议室模型")
ARMS = dict(branch="逐方案重估",refresh="重估后重选",sequential="顺序求解",profile="一步消元",
            reset="只写本次地图",handoff="核验后传位姿",veto="核验失败退回")
METRICS = dict(all_ok10="全图正确 · 10 cm",all_ok5="全图正确 · 5 cm",all_ok2="全图正确 · 2 cm",
               all_near="过近 · 10 cm",all_miss="漏面",edge_ok10="边缘正确 · 10 cm",
               obj_ok10="物体正确 · 10 cm",sse="全图 PSNR",obj_sse="物体 PSNR")
KEYS = [*METRICS,"all_rays","edge_rays","obj_rays"]


def numbers(row):
    return [float(row[k]) if row[k]!="" else None for k in KEYS]


def assemble(root):
    sources = {}
    def table(experiment,n):
        path = root/f"{experiment}_{n}.csv"
        sources[path.name] = sha256(path.read_bytes()).hexdigest()
        with path.open(encoding="utf8") as stream:
            rows = {}
            for r in csv.DictReader(stream):
                if int(r.get("case",0)):
                    continue
                key = r["query"],r.get("clock","arrival"),r["arm"]
                if key in rows or r["room"]!=n:
                    raise ValueError("mismatched records")
                rows[key] = r
            return rows
    scenes = []
    for n,label in ROOMS.items():
        fixed = table("joint",n)
        refresh = table("reassociate",n)
        single = table("single",n)
        current = table("repeated",n)
        verify = table("transfer",n)
        for q in sorted({k[0] for k in fixed}):
            payload = {}
            for mode in ("single","repeated"):
                arms = {}
                for arm in ("standard",*ARMS):
                    if mode=="single" and arm in ("handoff","veto"):
                        continue
                    if mode=="single":
                        if arm=="refresh":
                            first = refresh[q,"arrival","branch"]
                            if first["original"]!=fixed[q,"arrival","branch"]["state"]:
                                raise ValueError("reselection started elsewhere")
                        else:
                            first = fixed[q,"arrival","branch" if arm=="reset" else arm]
                        last = single[q,"final",arm]
                    else:
                        raw = verify if arm in ("handoff","veto") else current
                        first,last = [raw[q,k,arm] for k in ("arrival","final")]
                    for row in (first,last):
                        if any(row[k]!=fixed[q,"arrival","standard"][k]
                               for k in ("all_rays","edge_rays","obj_rays")):
                            raise ValueError("different reference support")
                    arms[arm]=[numbers(first),numbers(last)]
                payload[mode]=arms
            # CUDA single-step and CPU repeated scoring round SSE differently.
            for clock, (a,b) in enumerate(zip(payload["repeated"]["standard"],payload["single"]["standard"],strict=True)):
                if current[q,("arrival","final")[clock],"standard"]["state"] != (
                    fixed[q,"arrival","standard"] if clock==0 else single[q,"final","standard"])["state"]:
                    raise ValueError("different reference maps")
                for k,x,y in zip(KEYS,a,b,strict=True):
                    if x!=y and (not k.endswith("sse") or x is None or y is None or abs(x-y)>1.e-10):
                        raise ValueError("different reference estimates")
            scenes.append(dict(room=n,uid=q,**payload))
    if len(scenes)!=38:
        raise ValueError("incomplete room set")
    return dict(rooms=ROOMS,arms=ARMS,keys=KEYS,metrics=METRICS,views=scenes,sha=sources)


def build(folder):
    data = json.dumps(assemble(folder),ensure_ascii=False,allow_nan=False,separators=(",",":"))
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    if template.count("__RESULTS__")!=1:
        raise ValueError("template mismatch")
    return template.replace("__RESULTS__",data.replace("<","\\u003c"))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=ROOT/"results/s8")
    p.add_argument("--output",type=Path,required=True)
    a = p.parse_args()
    text = build(a.source)
    with a.output.open("x",encoding="utf8",newline="") as f:
        f.write(text)
