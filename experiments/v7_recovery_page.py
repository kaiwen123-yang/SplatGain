"""Join the four new histories by their non-spatial keys, preserving the separate historical browser."""
import argparse
import base64
import json
from experiments.v7_lineage_page import PUBLIC,SCENES,SLOTS,read
from experiments.v7_lineage_grid import status

TRACK={
 "lineage":{"v6":"v6 双确认","route_eval__enriched":"增补候选","reveal__strict_288":"离线 strict 288"},
 "sculpt_positions":{"network":"M 11 原图","network_joint":"开孔 1 轮","network_joint2":"开孔 2 轮",
   "network_joint4":"开孔 4 轮","network_joint8":"开孔 8 轮","network_joint8_boost":"开孔后补矩",
   "network_peak8":"只改峰值 8 轮","network_geometry8":"只改几何 8 轮","candidate_joint8":"不经 M 开孔 8 轮"},
 "deposit_positions":{"network_joint8__front":"只补前层","network_joint8__rear":"只补后层",
   "network_joint8__hole":"只补漏洞","network_joint8__joint":"无补矩全补","network_joint8_boost__joint":"补矩后全补"},
 "gap_positions":{"network_joint8_boost__tight":"限制新增前景","network_joint8_boost__tight_roll":"等量打乱限制",
    "network_joint8_boost__wide":"扩展保护邻域","network_joint8_boost__zero":"前层预算为零"},
 "fit_positions":{"tight_adaptive_6":"适应调整 6 步","tight_constrained_12":"保面 12 步","eight_adaptive_24":"开孔后调整 24 步",
   "tight_adaptive_24":"限制后调整 24 步","tight_adaptive_48":"限制后调整 48 步","tight_constrained_24":"保面 24 步"},
 "finish_positions":{"near__two":"保面后调矩","tight__two":"24 步后调矩","extended__two":"48 步后调矩",
   "filled__two":"全补后调矩","geometric__two":"解析起点调矩","center__two":"M 起点调矩"}
}
STEPS=("v6","network","network_joint","network_joint2","network_joint4","network_joint8",
      "network_joint8_boost","network_joint8_boost__joint","network_joint8_boost__tight","tight_constrained_12","tight_constrained_24","near__two")


def dataset():
    arms={k:v for choices in TRACK.values()for k,v in choices.items()}
    assert set(STEPS)<=set(arms)and len(set(arms.values()))==len(arms)
    records={}
    for r,n in ((3,1214),(7,5870)):
        values={key:read(PUBLIC/f"{key}_{r}.csv")for key in TRACK}
        assert all(len(rows)==n for rows in values.values())
        raw=bytearray()
        for i in range(n):
            t=values["lineage"][i]
            ordinal=int(t["ordinal"])
            assert all(all(u[i][k]==t[k]for k in ("scene","view","ordinal","radius"))for u in values.values())
            raw.extend([SCENES.index(t["scene"]),int(t["view"]),ordinal%256,ordinal//256])
            raw.extend(int(t[k])for k in SLOTS)
            raw.extend(int(values[src][i][col])for src in TRACK for col in TRACK[src])
            assert values["gap_positions"][i]["network_joint8_boost__joint"]==values["deposit_positions"][i]["network_joint8_boost__joint"]
            assert values["fit_positions"][i]["tight_constrained_24"]==values["finish_positions"][i]["near__source"]
        if r==3:
            assert sum(status(int(t["near__two"]))for t in values["finish_positions"])==118
            assert sum(status(int(t["network_joint8"]))for t in values["sculpt_positions"])==130
        records[r]=base64.b64encode(raw).decode("ascii")
    return dict(scenes=SCENES,slots=SLOTS,arms=arms,raw=records,path=STEPS,compare="near__two")


def build(check):
    template=(PUBLIC.parents[1]/"docs/v7_lineage.template.html").read_text(encoding="utf8")
    data=json.dumps(dataset(),ensure_ascii=False,separators=(",",":"))
    assert "<"not in data and template.count("@@LINES@@")==1
    body=template.replace("@@LINES@@",data).replace("同一细结构，在哪一步丢失？","开孔、补面之后，哪个位置真正恢复？")
    body=body.replace("每条地图记录都来自封图后的同一次原位置读回。","各批地图分别封存后，在同一位置读回。原历史 54 组仍在单独页面。")
    result=body.encode("utf8")
    assert len(result)<900000
    output=PUBLIC/"recovery.html"
    if not check:
        output.write_bytes(result)
    assert output.read_bytes()==result
    print(output.name,len(result))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    build(cli.parse_args().check)
