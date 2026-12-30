"""Reproduce the corridor brief directly from the published fold counts."""
import math
import sys
from experiments.v7_cr_check import ROOT,FOLDS,read

OUT=ROOT/"docs/V7_CORRIDOR.md"
BASE="map"
SEPARATE="dense_visible_any"
TOGETHER="dense_visible_merged"


def report():
    path=ROOT/"results/v7"
    def table(name):
        return read(path/(name+".csv"))
    def total(rows,key,arm,band="all",folds=FOLDS):
        data=[r for r in rows if r["arm"]==arm and r.get("band","all")==band and int(r["fold"])in folds]
        assert len(data)==len(folds)
        return sum(int(r[key])for r in data)
    rgb=table("cr_bank_rgb")
    def psnr(arm):
        return 10.*math.log10(65025.*total(rgb,"channels",arm)/total(rgb,"sse",arm))
    banks=table("cr_banks")
    def number(arm,key,band="all"):
        return total(banks,key,arm,band)
    def pct(arm,key="ok10",band="all",name="cr_banks",folds=FOLDS):
        data=banks if name=="cr_banks"else table(name)
        return 100.*total(data,key,arm,band,folds)/total(data,"valid",arm,band,folds)
    def three(arm):
        return " / ".join(f"{pct(arm,folds=(n,)):.2f}"for n in FOLDS)
    def row(label,arm):
        cells=[f"{pct(arm,k):.2f}%"for k in ("ok10","close","distant","miss")]
        return "|"+label+"|"+"|".join(cells)+f"|{psnr(arm):.2f}|"
    def count(arm):
        return number(arm,"ok10")
    full="full_"+SEPARATE
    gain=number(SEPARATE,"gain")
    harm=number(SEPARATE,"harm")
    assert gain-harm==count(SEPARATE)-count(BASE)
    comparison=[row("旧图，原相机",BASE),row("旧图，局部校正","full_map"),
                row("新旧高斯直接混合，原相机",TOGETHER),row("同文件分开判断，原相机",SEPARATE),
                row("同文件分开判断，局部校正",full)]
    size=table("cr_bank_size")
    assert total(size,"old","dense_visible")-total(size,"size","dense_visible")==12
    return f"""# 机器人走廊的 26% 代表什么

**先改建图时如何保留和选择表面，同时校正局部位姿。保留当前基线。** 错误中最常见的是表面比实测更近。多次观察混合成一个深度后，重访时本来能看见的远墙可能被前面的高斯遮住。

同一走廊走了三圈。每次用两圈建图，在剩下一圈的相机位置读图。拿地图读出的深度和这次相机测到的深度比较，相差不超过 10 厘米算一次命中。1,158 张图有 {number(BASE,"valid"):,} 个有效读数，旧图命中 {count(BASE):,} 个。6 次失跟保留在分母。这个数字不能用来推断画对了多少平方米，也没有独立的激光真值地图。

## 四个问题分别怎么看

|疑点|本轮能确认的证据|
|---|---|
|位姿|局部校正让旧图增加 {pct("full_map")-pct(BASE):.2f} 个百分点。即使回到建图用的原相机，旧图也只命中 {pct(BASE,name="cr_writes"):.2f}%。写入相机之间仍可能有误差。|
|标定和同步|录制包中 3,474 个来源帧及 1,158 个评分帧按历史流程处理后内容全匹配。内参、深度单位和时间配对检查通过。读图端统一改焦距、主点或比例没带来明显改善，物理外参和远距深度精度还需独立测量。|
|参考对齐|将前帧校正拟合成每圈一个刚体，交替分组验证为 {pct("cross_rigid",name="cr_camera"):.2f}%。单一错位解释力有限。参考是同一传感器测得的深度，远处也有重复性问题。|
|建图与读图|固定相机和同一份新文件，只把新旧高斯从混合渲染改为分开判断，增加 {pct(SEPARATE)-pct(TOGETHER):.2f} 个百分点。旧流程下的联合、池化和外部求解都在 26% 左右，直接激活全部透明点还会退步。|

## 用同一把尺子比较

过近、过远、漏面均越低越好。PSNR 以全部颜色通道合计，越高越好。原相机固定为离线 X1。局部校正只从评分前的观测转移已有的定位修正。

|方法|10 cm 命中|过近|过远|漏面|PSNR dB|
|---|---:|---:|---:|---:|---:|
{chr(10).join(comparison)}

新文件把旧图中透明度非零的点保留在第一组。第二组来自另两圈更密集的写入帧，优先保留多角度都能确认、其他测量很少穿过的点。两组分别渲染，第二组覆盖达到 0.5 才用它的表面，否则保留第一组。每折文件比旧图小 4 字节。需要处理更多输入和两次渲染，尚未验证速度。

- 原相机三折命中率分别从 {three(BASE)} 升至 {three(SEPARATE)}，单位为百分比。修对 {gain:,} 个读数，改错 {harm:,} 个，净增 {gain-harm:,} 个。
- 4 米及以上从 {pct(BASE,band="far"):.2f}% 升至 {pct(SEPARATE,band="far"):.2f}%，仍是最弱项。2 至不足 4 米从 {pct(BASE,band="mid"):.2f}% 升至 {pct(SEPARATE,band="mid"):.2f}%。
- 直接调用原始帧，稀疏和密集候选的跨圈重投影分别为 {pct("writes_median",name="cr_transfer"):.2f}% 和 {pct("dense_median",name="cr_transfer"):.2f}%。后者再让旧图补缺为 {pct("dense_backfill",name="cr_transfer"):.2f}%。这需要保存原始帧，不能算作独立高斯图的成绩。

## 下一步

先在相同候选和相同时间预算下，比对规则、池化、外部求解和大型 Transformer。逐次判断应该校正相机、保住旧面还是增加新面，同时计算修好多少、损伤多少、有没有把背景推得过远以及颜色退化多少。另用已知距离的静态标靶验证远处测量与彩深对齐，再到新场地复验。

同一地点的三次交叉验证尚不足以认定跨场地泛化、注意力贡献或十倍加速。此页和[第 119 至 120 节](V7.md)均为开发诊断。可运行 `python -B -m experiments.v7_cr_map_check` 及 `python -B -m experiments.v7_cr_summary --check` 复核。

[采集核验](../results/v7/corridor_bag.csv) · [相机](../results/v7/cr_camera.csv) · [邻帧](../results/v7/cr_patches.csv) · [同图重读](../results/v7/cr_banks.csv) · [颜色](../results/v7/cr_bank_rgb.csv) · [容量](../results/v7/cr_bank_size.csv) · [当日日志](../logs/2026-12-30.md)
"""


if __name__=="__main__":
    assert __debug__ and sys.argv[1:]in ([],["--check"])
    data=report().encode("utf-8")
    if sys.argv[1:]:
        assert OUT.read_bytes()==data
    else:
        OUT.write_bytes(data)
    print("corridor brief",len(data),"bytes")
