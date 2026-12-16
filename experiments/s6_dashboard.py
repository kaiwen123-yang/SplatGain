"""Build a self-contained Chinese reader for the S6 CSV, without private assets."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROOMS = ["bonn","vista","vista_new","vista_b3","meeting"]
PANELS = [
    ("寿命与几何","在同一个调用排序下，比较不同的放宽保留时间。最小尺度固定保留时，中尺度的续期由模型或固定年龄决定。",
     [("duration","keep","保持地图"),("duration","fixed_tier","中尺度一批"),
      ("equal","fixed","全学习寿命"),("duration","fixed_one","全部一批"),
      ("duration","fixed_permanent","全部永久"),("duration","fixed_cap2","学习，最多两批"),
      ("cap","fixed_middle2","固定两批"),("cap","fixed_middle3","固定三批"),
      ("cap","fixed_mlp_cap2","等参 MLP，学习限两批")]),
    ("调用与证据","固定数量取非空格的四分之一。对照时先选相同的格，再改变网络或输入。原价在本批没有触发注意力。",
     [("primary","keep","保持地图"),("primary","local","局部，学习寿命"),
      ("primary","call","原价门控"),("priced","no_price","去价格"),
      ("equal","fixed","固定数量注意力"),("equal","fixed_mlp","同位置 MLP"),
      ("equal","fixed_wrong","错配历史身份"),("equal","fixed_current","仅当前帧"),
      ("controls","fixed_random","等量随机"),("controls","fixed_regret","原可修正量"),
      ("controls","fixed_conflict","仅按冲突"),("controls","full","全量注意力")]),
    ("限时复核","同一计时窗口的真实服务时间，两种执行顺序均计入。每个查询只查看截止前已完成的最新地图。",
     [("budget","keep","保持地图"),("budget","local_tier","原分级局部"),
      ("budget","call","原价门控"),("budget","matched","同位置 MLP"),
      ("budget","local_cap2","局部，最多两批"),
      ("budget","fixed_cap2","注意力，最多两批"),("budget","fixed_mlp_cap2","MLP，最多两批"),
      ("budget","hurdle_cap2","稀疏门控注意力"),("budget","hurdle_mlp_cap2","稀疏门控 MLP")]),
    ("固定两批复跑","中尺度保留两批，小尺度持续保留。这里保留原始计时，走廊种子 47 局部模型的一帧耗时 597 ms。整组重测后不限时地图完全一致，时限敏感性另见 S6_BUDGET。",
     [("follow","keep","保持地图"),("follow","local_middle2","仅首级局部"),
      ("follow","fixed_middle2","注意力"),("follow","fixed_mlp_middle2","同位置 MLP"),
      ("follow","fixed_wrong_middle2","历史身份错配")])]


def collect(path):
    lookup = defaultdict(list)
    with path.open(encoding="utf8",newline="") as f:
        for r in csv.DictReader(f):
            key = (r["suite"],r["method"],r["room"],r["period_ms"] or r["readout"])
            lookup[key].append([int(r[k]) for k in ("valid","correct10","correct5")])
    output = []
    for name,description,records in PANELS:
        models = []
        for suite,method,label in records:
            timed = suite in ("budget","follow")
            values = {}
            for clock in (("100","150","arrival","final") if timed else ("arrival","final")):
                values[clock] = []
                for seed in (11,29,47):
                    branch = suite+(str(seed) if timed else "")
                    task = method if method=="keep" else method+"_"+str(seed)
                    row = []
                    for room in ROOMS:
                        points = lookup[branch,task,room,clock]
                        if len(points)!=(2 if clock.isdigit() else 1):
                            raise ValueError((branch,task,room,clock,len(points)))
                        row.append([sum(col)/len(col) for col in zip(*points,strict=True)])
                    values[clock].append(row)
            models.append(dict(label=label,key=method,values=values))
        output.append(dict(name=name,description=description,models=models))
    return output


def build(source,path):
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    data = json.dumps(collect(source),ensure_ascii=False,separators=(",",":"),allow_nan=False)
    with path.open("x",encoding="utf8",newline="") as f:
        f.write(template.replace("__DATA__",data))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=ROOT/"results/s6/summary.csv")
    p.add_argument("--output",type=Path,required=True)
    a = p.parse_args()
    build(a.source,a.output)
