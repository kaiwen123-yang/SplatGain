# SplatGain 研究工作稿与第二批复核表

[唯一规划](../../IROS_SYSTEM.md) · [研究稿源码](study.typ) · [数值生成](numbers_from_maps.py) · [素材出处](visuals/samples.csv) · [上一版稿件](../README.md)

> [后续证据与模拟技术审查](../../IROS_AUDIT_20261228.md)已单列 12 月 28 日交接后关闭的三组交付。本文、PDF 与数字包 B 保留原截面。引用数字时请标识版本。

2026-12-28 北京时间。八页正文和两页补充。证据截面为 [df79486](https://github.com/kaiwen123-yang/SplatGain/tree/df7948629c51f340949311223b604a13edf85b40)。工作稿用于研究讨论，非正式会议排版或已投稿稿件。数据来源覆盖开发序列、历史短段、实际重放和受控模拟，多次读相同地点不增加地点数。三个科研主张都需保留文中的限制。补充页 S1 解释同一动作下的相机修订，S2 对照原始冷启动复测、两种新前端、独立扫描和物体外环。额外 ETH3D 及新算子尚未关闭的交付不参与工作稿结论。

## 生成与核验

在仓库根目录用 Python 运行。构建时使用 typst 0.15.2 的 Python 接口和 PyMuPDF。正文使用 Libertinus Serif 与 DejaVu Sans。不同环境的字体与 PDF 编码可能改变文件摘要。检查脚本验证数据源、示例指纹、页数、版心、可点击链接与仓库目标。图像由[复现脚本](../../../experiments/revision_figures.py)从已核对的公开许可图和模拟读回生成，正文图注给出归属。无需原始影像即可核对已有表和编译。

```sh
python -B docs/study/revision/numbers_from_maps.py
python -B docs/study/revision/build.py --output SplatGain-IROS-study-20261228.pdf
```

## 逐视角增量 B

B 使用 A 的公开版本作为基底。按[清单验证器](../../../experiments/current_evidence.py)限定的数据来源和列名，只读数值表、索引与 SHA-256。共有 10,518 个逻辑表、207,110 行，重新计算 393,358 个已有汇总单元。新存 9,399 个不同表、188,153 行。表内复用 1,059 次，另 60 次只引用 [A 的公开文件](https://github.com/kaiwen123-yang/SplatGain/releases/download/iros-evidence-20261227-a/SplatGain-views-20261227-A.zip)。验证 B 的这 60 个引用只需 A。若要复核 A 自身的所有来源，请遵循[第一批说明](../EVIDENCE_A.md)。

```sh
python -B -m experiments.current_evidence --zip SplatGain-views-20261228-B.zip --previous SplatGain-views-20261227-A.zip
```

| 对象 | 字节 | SHA-256 |
|---|---:|---|
| 工作稿 PDF |729,509|`dfb6ba374557a788e11672c17ac09cd39bcb5e9be4ebc198fde731bbb173b57a`|
| 增量 B |34,232,300|`bb19a56361eaf240c5f5be4de435baa4c33d05dbf259a0fb4b500d68022e9417`|

13 个预生成表格对象共 723 个数值，来自 24 份已标识的数据源。含备用控制表。数字包限定于公开实验数值。没有私有走廊的逐帧图像、轨迹、可逆地图、原始数据、训练张量、凭据或机器路径。仅凭数值附件无法复原或重新评分未公开实录。
