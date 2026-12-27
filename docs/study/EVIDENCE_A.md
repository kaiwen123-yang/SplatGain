# 2026-12-27 第一批整图与重访的逐视角复核

本附件只包含公开数据和合成场景的逐视角数值，覆盖同相机重建、光学模型、首次完整外推、相机干预、九种动作、实际重访、合成变化和原生路径复核。主要研究判断见[唯一规划](../IROS_SYSTEM.md)。本批不包含同一晚尚未结项的实验。

## 独立回读

需要本次提交中的实验与汇总表、[本次数值包](https://github.com/kaiwen123-yang/SplatGain/releases/download/iros-evidence-20261227-a/SplatGain-views-20261227-A.zip)和[上轮增量](https://github.com/kaiwen123-yang/SplatGain/releases/download/iros-review-20261226/SplatGain-v3z-v3ae-numerical-views.zip)。保留附件原名。在仓库根目录执行下列命令即可用 Python 标准库复查。可以在文件名前加目录。

```sh
python -B -m experiments.field_evidence --zip SplatGain-views-20261227-A.zip --previous SplatGain-v3z-v3ae-numerical-views.zip
```

| 内容 | 数量 |
|---|---:|
| 逻辑条件 / 逐视角行 | 1,649 / 33,101 |
| TUM / ETH3D / 合成条件 | 725 / 684 / 240 |
| 回用旧载荷 / 本批复用 | 50 / 411 |
| 新增唯一数值表 / 唯一行 | 1,188 / 28,739 |
| 从数值复算的汇总单元 | 56,056 |
| 附件总字节 | 4,699,430 |

附件的 SHA-256 为 `7385254c4eab405141bdfaa38dcfe1d2e8a84fe3b929bf33ce5121751ab5151b`。原始行的索引见 index.csv，同表内容只保留一次。表内重复引用是一份数值对多个实验条件，不是独立样本。前一包引用限于 50 条能按内容直接定位的记录。已发布的逐步拟合曲线在版本控制中，不额外装入该包。

逐项检查路由、表头、列宽、非有限值、读图相位、有效测量分区、边缘、分辨率、图像通道、三点正确数与成对计数。按原始误差、分子和分母重新计算几何率和 PSNR，从每帧标量再求 SSIM 和 LPIPS 均值。没有借此独立验证传感器真值、重新计算特征距离或恢复任何地图。受控实采只在仓库发布全部帧合并后的无图像统计，不能从本附件重放私人场地。

数值来源包括 Sturm 等的 [TUM RGB-D Benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）和 Schöps 等的 [ETH3D SLAM](https://eth3d.ethz.ch/slam_datasets)（[站点许可](https://eth3d.ethz.ch/)，[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)）。本包提供项目计算的分数与索引，没有原始采集、图像、相机轨迹、地图、权重或模型训练输入。合成条件由本仓库的标定几何生成。

## GitHub 回读状态

[公开发布](https://github.com/kaiwen123-yang/SplatGain/releases/tag/iros-evidence-20261227-a)对应 [f1a7a5a](https://github.com/kaiwen123-yang/SplatGain/tree/f1a7a5a08d7a70447979374076d0f08dc25c4c35)。上传前、草稿回读和公开回读的三次核验均复现上表和摘要。发布后的原文件再次通过 ZIP CRC、内部清单、上一包引用与 56,056 个汇总单元复算。服务器临时的上传 ZIP 已删除。
