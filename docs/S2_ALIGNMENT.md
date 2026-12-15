# 同一条射线在两个分辨率上为何给出相反标签

[原始协议与失败确认](S2_MODEL.md) · [匹配光栅](../experiments/s2_alignment.py) · [目标替换](../experiments/s2_retarget.py) · [两因素实验](../experiments/s2_factorial.py) · [评价器](../experiments/s2_recheck.py) · [测试](../tests/test_s2_alignment.py)

**先区分两种冲突。** 前期厨房的 +86 与 −216 是固定渲染、改变评分深度。这次固定深度、点和射线，改变的是投影协方差中的像素方差。两种问题都能导致错误标签，修复其中一个不能证明另一个也解决。

## 1　光栅一致性

原尺寸像素与内部格点满足 $u_h=4u_l+1$。相应地，中心偏差和投影雅可比分别缩小到四分之一。若 $S_h=J_h\Sigma J_h^\top+0.09 I$，保持椭圆二次型相同要求

$$
S_l=S_h/16=J_l\Sigma J_l^\top+(0.09/16) I .
$$

两端都直接用 0.09，会把内部格点的平滑项换算成原图的 1.44 像素平方，令原图上尚未覆盖的像素在训练标签里已经有了表面。只在用于近似原图的内部读出改为 0.005625，保留原始渲染器默认值。该结论针对抽样同一条射线，不适用于做了区域平均的缩略图。

只取四个开发场景的 28 份有后继标签的前缀。每个前缀 2 个后继建图视角、7 个候选、每视角 19200 条原图对应射线，共 7,526,400 个比较位置，检查所有 RGB、深度矩、不透明度和硬深度通道。最大绝对差为 $3.56\times10^{-14}$ 以内。没有拿留出深度调节方差。

**一个具体反例。** 在 Bonn 相同射线上，缩小切向并降低峰值的动作，原始传感器净变化从 +491 变为 −1701.5。联合权重信号从 +192.75 变为 −1131.08。这里每个前缀先对两个未来建图视角取均值，再跨区域与前缀累加，故会有非整数。全像素复算后按面积除以 16，原始净值 −1611.19，与匹配射线方向一致。[标签记录](../results/s2/alignment.json)

## 2　固定其他因素，拆开输入与监督

看过首次结果后的追加实验，仅用原四段开发空间。完全排除新增办公室和会议室。每个训练折只用另外三段。沿用原初始种子、模型、训练步数、采样与可信权重。先仅改目标为同射线匹配或全像素面积归一化，后者使用每 4×4 原图格点共享的低分辨率置信度。再测只改输入及两者都改。每批为 2 模型 × 2 操作 × 3 种子 × 4 折，各 48 次拟合。原始和单改目标两项复用决策，重复评分逐字段相同。

表格均为 640×480 查询到达前 10 cm 正确数相对不编辑的净变化，同场景三个初始化平均并取整。没有按种子挑选或提前停止。

| 专用模型 | Bonn | 桌面 | 走廊 | 厨房 |
|---|---:|---:|---:|---:|
| 原输入和目标 | −16550 | −45232 | −24065 | −43487 |
| 只改输入 | −6137 | −27528 | −11970 | −39779 |
| 只改同射线目标 | −7771 | +17568 | +649 | −13326 |
| 只改为全像素目标 | −9277 | +19097 | −705 | −10437 |
| 两端同射线校正 | −11550 | +27004 | +11661 | +17442 |
| 同口径 MLP，两端校正 | −11040 | +27336 | +8032 | +19747 |
| 显式几何，两端校正中的相同输入 | +7313 | +3734 | +130 | −9110 |
| 统一放宽切向 | −27558 | +41426 | +7053 | +22427 |

| 专用两端校正 | 三种子逐次净正确 | 5 cm 净正确均值 | 过近变化 | 漏面变化 | 物体净正确 | 终态 10 cm 净正确 |
|---|---|---:|---:|---:|---:|---:|
| Bonn | −10860 / −14434 / −9356 | −29630 | +16189 | −8482 | 无掩膜 | −12805 |
| 桌面 | +29350 / +27595 / +24068 | +25103 | −9801 | −22652 | +691 | +15946 |
| 走廊 | +11293 / +11785 / +11905 | +11881 | −1750 | −11287 | +866 | +8022 |
| 厨房 | +16776 / +18694 / +16856 | +27833 | +2750 | −15117 | +334 | +7735 |

三条 VisTa3D 开发片段都转为正，Bonn 全部退化。只有走廊同时胜过 MLP、显式几何和统一放宽。厨房虽然补回缺测，过近也增加。模型依赖场景、简单基线仍很强，不支持直接扩大层数。这项研究只涉及修正训练和特征投影尺度，不改变首次确认的结果。

[目标替换动作](../results/s2/retarget.json) · [评分](../results/s2/recheck.json) · [四格动作](../results/s2/factorial.json) · [四格评分](../results/s2/factorial_scores.json)

~~~bash
# 在已冻结的地图和输入上执行。WSL CUDA 生成，Windows CPU 可通过同一工作区拟合。
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B experiments/s2_alignment.py --features work/s2/features01 --folder work/s2/aligned01 --output work/s2/alignment_repeat.json
python -B experiments/s2_retarget.py --folder work/s2/features01 --aligned work/s2/aligned01 --output work/s2/retarget_repeat.json
python3 -B experiments/s2_recheck.py --output work/s2/recheck_repeat.json
python3 -B experiments/s2_factorial.py features --folder work/s2/paired01
python -B experiments/s2_factorial.py fit --folder work/s2/paired01 --features work/s2/features01 --paired work/s2/aligned01 --output work/s2/factorial_repeat.json
python3 -B experiments/s2_recheck.py --factorial --output work/s2/factorial_scores_repeat.json
~~~

上述复核使用新目录。评分脚本始终读仓库已封存的动作。独立重训先比较动作再解释变化。训练只是小批量代理，所有工作站结果都不等同于相同板载开销。
