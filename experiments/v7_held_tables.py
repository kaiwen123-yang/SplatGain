"""Publish the preregistered contrast tables in readable form. No model or measurement dependency."""
import argparse
from experiments.v7_balance import PUBLIC,build,encode,PLACES
from experiments.v7_protocol import SEEDS,HELD,ACTORS,EXTERNAL,ROOT_ARMS,EXTRA
from experiments.v7_results import read

DEST=PUBLIC.parents[1]/"docs/V7_HELD_TABLES.md"


def document():
    files=build(PUBLIC)
    for k,r in files.items():
        assert encode(r)==(PUBLIC/(k+".csv")).read_bytes()
    values={(t["arm"],t["location"]):t for t in files["held_totals"]}
    diffs={(t["arm"],t["control"],t["metric"]):t for t in files["held_differences"]}
    raw={(t["scene"],t["arm"]):t for t in read(PUBLIC/"held_object_scores.csv")}
    out=["# 十一个留出物体的配对表","",
         "[结论与限制](V7_HELD.md) · [登记](V7_TEST.md) · [逐图](../results/v7/held_object_scores.csv) · [复算程序](../experiments/v7_held_tables.py)","",
         "统计单位为物体和场地。命中与损伤给原始计数，百分数为各物体先求比率、同一场地等权、再在有定义的场地间等权。没有分母以 NA 保留。"
         "全部 210 个设置的逐物体原始分数另见逐图表。重复种子不累计作新的场地。",""]
    def write(header,rows):
        out.extend(["| "+" | ".join(header)+" |","|---"+"|---:"*(len(header)-1)+"|"])
        for row in rows:
            assert len(header)==len(row)
            out.append("| "+" | ".join(map(str,row))+" |")
        out.append("")
    def f(t,k):
        v=t[k]
        return "NA"if v is None else str(v)if isinstance(v,int)else f"{v:.5f}"
    def panel(arms,keys,title):
        rows=[[a,*[f(values[a,"all"],k)for k in keys.split()]]for a in arms]
        write(["设置",*title.split()],rows)
    main=[f"I_{j}_joint_primary"for j in SEEDS]
    base=[*ROOT_ARMS,*EXTERNAL]
    group=[f"I_{j}_{a}_primary"for j in SEEDS for a in ACTORS["I"]]
    assert all(values[k,"all"]["obj3_n"]==5935 and values[k,"all"]["obj7_n"]==23833 for k in group+base)
    out.extend(["## 1　主设置与对照","","物体 3 px 和 7 px 有效分母分别为 5,935 和 23,833。外环过近、漏面、损伤和 LPIPS 越低越好。",""])
    panel([*base,*group],"obj3_hit obj7_hit narrow3 narrow7 object2 object10 object_miss ring_close",
          "3px命中 7px命中 3px% 7px% 物体2cm% 物体10cm% 物体漏面% 外环过近%")
    panel([*base,*group],"geometry2 geometry10 missing near damage psnr ssim lpips",
          "全图2cm% 全图10cm% 漏面% 过近% 损伤% PSNR SSIM LPIPS")
    out.extend(["## 2　按物体与地点","","物体名保留原始目录。NA 的物体仍参加其余有定义的全图和物体统计。",""])
    for r in (3,7):
        key=f"obj{r}_hit"
        out.extend([f"### {r} px 严格三点命中",""])
        rows=[]
        for s in HELD:
            den=int(raw[s,"protected"][f"obj{r}_n"])
            rows.append([s,den,*[(raw[s,a][key]if den else "NA")for a in ("protected","analytic","go160","go640",*main)]])
        write(["物体","分母","保护","解析","外部160","外部640","联合11","联合29","联合47"],rows)
    for place in PLACES:
        out.extend([f"### {place}",""])
        arms=[*base,*[f"I_{j}_{k}_primary"for j in SEEDS for k in ("joint","pooled","outer")]]
        write(["设置","3px%","7px%","物体2cm%","全图10cm%","损伤%","漏面%","LPIPS"],
            [[a,*[f(values[a,place],k)for k in ("narrow3","narrow7","object2","geometry10","damage","missing","lpips")]]for a in arms])
    out.extend(["## 3　留一场地与逐项胜负","",
         "差值取联合减对照，比例的差值以百分点计。胜负已按指标方向处理。最小和最大为分别去掉一个地点后重算的差，不能当作统计置信区间。",""])
    for j,actor in zip(SEEDS,main,strict=True):
        out.extend([f"### 种子 {j}",""])
        rows=[]
        for k in ("pooled","outer","both","detached","untaught","local"):
            target=f"I_{j}_{k}_primary"
            for measure in ("narrow3","narrow7","geometry10","damage","missing","lpips"):
                t=diffs[actor,target,measure]
                assert t["places"]==4
                rows.append([k,measure,*[f(t,c)for c in ("delta","minimum","maximum")],
                    *[str(t[p+"_better"])+" / "+str(t[p+"_worse"])for p in ("places","objects")]])
        write(["对照","指标","差","最小","最大","场地胜/负","物体胜/负"],rows)
    out.extend(["## 4　同权重改变读写与训练消融","","全部列出，不按结果重新选择主要写法。",""])
    panel([f"I_{j}_joint_{v}"for j in SEEDS for v in ("primary","same","open","center","stereo",*(t.name for t in EXTRA))],
          "obj3_hit obj7_hit narrow3 narrow7 object2 geometry10 missing damage lpips",
          "3px命中 7px命中 3px% 7px% 物体2cm% 全图10cm% 漏面% 损伤% LPIPS")
    out.extend(["## 5　旧表面与纹理对照","","按 3 px 标准分别给出原来正确变错、错误变正确的原始数。纹理、平坦处使用各自掩膜。",""])
    panel([*base,*group,*(f"I_{j}_joint_same"for j in SEEDS)],"harmed gained miss pattern3_damaged pattern3_healed flat3_damaged flat3_healed",
          "全图损伤 全图修复 全图漏面 纹理损伤 纹理修复 平坦损伤 平坦修复")
    out.extend(["## 6　前代在同一批对象上的配对","","G 与 H 各自按同一 primary 规则与同族池化及外置求解对照。",""])
    panel([f"{x}_{j}_{k}_primary"for x in ("G","H")for j in SEEDS for k in ("joint","pooled","outer","both","local")],
          "obj3_hit obj7_hit narrow3 narrow7 geometry10 missing damage lpips",
          "3px命中 7px命中 3px% 7px% 全图10cm% 漏面% 损伤% LPIPS")
    return "\n".join(out).encode("utf8")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--write",action="store_true")
    opt=cli.parse_args()
    data=document()
    if opt.write and not DEST.exists():
        DEST.write_bytes(data)
    assert DEST.read_bytes().replace(b"\r\n",b"\n")==data
    print("verified",DEST.name,len(data))
