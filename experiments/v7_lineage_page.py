"""Build a self-contained, non-spatial paired comparison of fixed physical profiles."""
import argparse
import base64
import json
from experiments.v7_results import PUBLIC,read
from experiments.v7_lineage_grid import items
from experiments.v7_lineage_check import check,publish,SCENES

SLOTS=("coincident","same_scale","v6_stage","evidence","sensor","no_sensor","k_stage","available","blocking")
NAMES={"v6":"v6 双确认 11","reveal":"重拟合","route_eval":"G 初图和终图","field_h_11":"H 11",
       "virtual_map":"中点","halo_field":"全幅侧点","withdrawal":"两端复核","riskblend":"离线双场",
       "compensation":"重访控制"}
TEXT={"rgbd_288":"RGB-D 288 步","strict_288":"严格 288 步","joint_288":"联合 288 步",
 "protected":"保护","enriched":"增补候选","joint_11":"联合 11","joint_primary":"联合主更新",
 "pooled_primary":"池化主更新","outer_primary":"外解主更新","middle_16":"双确认 16 步","strict_16":"严格 16 步",
 "masked":"三点限于块内","adjacent":"仅中心限于块内","full":"全幅","colour":"光度证据",
 "colour_gain":"光度与双向改峰","colour_coverage":"光度与保覆盖","gain_sensed":"改峰与观测判断",
 "gain_barrier":"改峰与保面","coverage_cover":"保护提议与双向复核","coupled_cover":"K 与双向复核",
 "half_thick":"等分厚度","strict_binary":"严格二选一","neural_binary":"加入 K 二选一",
 "gate_stable_raise_only":"稳定后提高峰值","joint_direct":"联合直接","joint_shared":"共享峰值",
 "joint_guard":"覆盖限制","pooled_shared":"池化共享峰值","outer_shared":"外解共享峰值","write":"真实写入",
 "joint_calibrated":"联合重标定","pooled_calibrated":"池化重标定","outer_calibrated":"外解重标定"}


def title(stage,name):
    if stage.startswith(("aperture_field_","observed_field_")):
        prefix=("K "if stage.startswith("aperture")else "L ")+stage.split("_")[-1]
    else:
        prefix=NAMES[stage]
    return prefix+" · "+TEXT[name]


def data():
    arms={"v6":NAMES["v6"],**{k:title(stage,name)for k,stage,name in items()}}
    assert len(set(arms.values()))==len(arms)
    output={}
    for r,n in ((3,1214),(7,5870)):
        rows=read(PUBLIC/f"lineage_{r}.csv")
        assert len(rows)==n
        body=bytearray()
        for t in rows:
            i=int(t["ordinal"])
            body.extend((SCENES.index(t["scene"]),int(t["view"]),i%256,i//256))
            body.extend(int(t[k])for k in (*SLOTS,*arms))
        output[r]=base64.b64encode(body).decode("ascii")
    return dict(scenes=SCENES,slots=SLOTS,arms=arms,raw=output)


def build(verify):
    result=check(PUBLIC,None)
    publish(PUBLIC/"lineage_summary.csv",result,False)
    content=json.dumps(data(),ensure_ascii=False,separators=(",",":"))
    template=(PUBLIC.parents[1]/"docs/v7_lineage.template.html").read_text(encoding="utf8")
    assert template.count("@@LINES@@")==1 and "<"not in content
    rendered=template.replace("@@LINES@@",content).encode("utf8")
    assert len(rendered)<900000
    path=PUBLIC/"positions.html"
    if not verify:
        path.write_bytes(rendered)
    assert path.read_bytes()==rendered
    print(path.name,len(rendered))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    build(p.parse_args().check)
