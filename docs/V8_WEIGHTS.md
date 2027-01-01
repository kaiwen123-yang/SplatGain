# v8 至 v10 公开推理权重与复验

## v10 额外 12 份

[推理参数](https://github.com/kaiwen123-yang/SplatGain/releases/tag/iros-v10-surface-20270101) · [清单](../results/v10/weights.csv) · [回执](../results/v10/weight_receipts.csv) · [生成与读回](../experiments/v10_weights.py) · [方法](V10.md)

12 份合计 2,063,800,968 字节。与早两代合计 120 份互异文件，20,495,075,424 字节。每份 92 个 float32 数组，共 42,989,678 个参数。标签对应 58ffe1d1，实际训练程序来自 91707122。每种方法的三个种子都保留，不按开发表现挑选。只用 TUM fr2/xyz、fr2/desk 和 fr3/long_office_household 的拟合窗口。权重不含私有图像、地图、位姿或优化器。不能将 v9 同尺寸权重混入 v10 前向。

```bash
python -B -m experiments.v10_release_check
python -B -m experiments.v10_release_check --github
python -B -m experiments.v10_weights --check SplatGain-v10-joint-11.npz
```

最后一条需在可导入项目及 PyTorch 的环境中指定已下载的单个 NPZ 路径，前两条无需下载参数。

## v8 与 v9 历史汇总

两代合计 **108 份不同的公开模型，18,431,274,456 字节**。v9 的额外前景网络与 v8 底图分开载入。

## 2027-01-01 共享相机分布和离散前景选择

[第 17 至 19 节](V9.md) · [参数下载](https://github.com/kaiwen123-yang/SplatGain/releases/tag/iros-v9-partition-20270101) · [源和摘要](../results/v9/partition_weights.csv) · [附件回读](../results/v9/partition_receipts.csv)

在同样三条 TUM 录像上独立训练，使用 60 个窗口及 6 个内部诊断。四种结构各三个种子，保留 600 步。每个文件 92 个 float32 数组、42,989,678 个参数。只导出权重。发布前从草稿逐对象完整读回，发布后再查元数据。验证指定文件时同时按文件名选择模型。

```bash
python -B -m experiments.v9_partition_receipts
mkdir -p work/one-model
gh release download iros-v9-partition-20270101 --repo kaiwen123-yang/SplatGain \
  --pattern SplatGain-v9-partition-conditional-11.npz --dir work/one-model
python -B -m experiments.v9_partition_weights --check work/one-model/SplatGain-v9-partition-conditional-11.npz
```

Python 入口为 `experiments.v9_partition_weights.read_npz(Path(...))`。该模型还需要 `v9_options` 生成的写入端候选。它不包含主图或轨迹。此阶段的实际地图验收与训练指标必须分开。

## v8 原四批

四个预发布共 **96 份不同的公开推理权重，16,367,473,488 字节**。[初次 69 份](../results/v8/public_receipts.csv)和[续训 27 份](../results/v8/contrast_receipts.csv)分别保持原登记顺序。两批不含私有场景或恢复状态。前者中的 residual_fit / odds / 11 对应第 106 节的网络，后者是第 135 节未通过替换条件的对照，不能互换。

## 2027-01-01 有向响应与结构监督

[参数发布](https://github.com/kaiwen123-yang/SplatGain/releases/tag/iros-v8-contrast-20270101) · [来源、SHA-256 和种子](../results/v8/contrast_weights.csv) · [网络和损失](../src/splatgain/v8_contrast.py) · [评价](../results/v8/contrast_effect.csv)

使用下文相同的 60 个原 TUM 拟合窗口和 6 个内部诊断窗口，从每个种子的 odds 终点继续训练 480 步。九种设置使用同样的状态键和形状，仍须按文件名中的具体结构创建模型。27 份均为 101 个 float32 数组、42,620,266 个参数，文件各 170,509,480 字节。每个附件上传到草稿后逐字节下载并验算，发布后按清单再次逐件核对 GitHub 元数据和标记。导出时在内存中从原参数生成，不保留另一套发布包。

```bash
python -B -m experiments.v8_contrast_receipts
python -B -m experiments.v8_contrast_weights --list
mkdir -p work/one-model
gh release download iros-v8-contrast-20270101 --repo kaiwen123-yang/SplatGain \
  --pattern SplatGain-v8-contrast_fit-signed-11.npz --dir work/one-model
python -B -m experiments.v8_contrast_weights --check work/one-model/SplatGain-v8-contrast_fit-signed-11.npz
```

在设置好源码路径的 Python 中用 `from experiments.v8_contrast_weights import entries, model` 替换下文旧清单的导入，文件名相应替换，参数载入检查相同。加 `--github` 给 `experiments.v8_contrast_receipts` 可在线检查本批的标签、发布和各附件。

## 2026-12-31 第一批四类实验

[逐份文件的清单](../results/v8/public_weights.csv) · [校验与导出](../experiments/v8_public_weights.py) · [保护后完整推理](V8_PROTECTED.md) · [早一版联合推理](V8_REPLAY.md)

这里的材料用于检查同一项目中多个对照是否使用了登记的权重。先从清单选定阶段、结构和种子，再用对应的加载类。只需下载要复核的一项。原有两个预发布文件直接引用。其它模型各自保留一份可查验的参数文件，按好坏全部列入。

| 阶段 | 份数 | 每份参数量 | 解释 |
|---|---:|---:|---|
| ray_learn |12|42,600,286|原始 64 射线联合消元和对照，1,440 步|
| refit |12|42,611,050|相同结构的可微渲染续训，480 步|
| residual_fit |24|42,620,266|在自由空间保护和写入修色后再训练 480 步，包括前瞻六段的主方法 odds 11|
| joint_pose |21|42,620,266|按来源相机真实反投影的七类干预，另 480 步，不用于前瞻六段|

[67 个对照文件](https://github.com/kaiwen123-yang/SplatGain/releases/tag/iros-v8-controls-20261231) · [odds 11](https://github.com/kaiwen123-yang/SplatGain/releases/tag/iros-v8-protected-20261231) · [早期 joint 11](https://github.com/kaiwen123-yang/SplatGain/releases/tag/iros-v8-20261231) · [逐件直接下载地址和签收表](../results/v8/public_receipts.csv)

三次预发布共 69 个文件、11,763,717,528 字节。新增的 67 份全部在草稿阶段经实际下载读回并核对字节数和 SHA-256，公开后重新通过 GitHub 查验每个附件的编号、大小、摘要和所属提交。传输中断时只清除同一草稿中未完成、无内容摘要且无下载的临时项。已完成项不重复发送。公开附件不含优化器，后续续训仍需保留服务器的终点。

运行 `python -B -m experiments.v8_public_receipts` 离线核对两张表。另加 `--github` 会以 gh 读取三个发布和标签的最新元数据，不下载模型。文件内容验证另见下文。

## 取得一项

在包含该索引的源码检出根执行。使用 Python 3.11 或更高版本及 NumPy。读取清单的 tag 列与 file 列。普通注意力的 11 号只是下载示例，前瞻主比较见单独的[重建方式](V8_PROTECTED.md)。

```bash
python -B -m experiments.v8_public_weights --list
mkdir -p work/one-model
gh release download iros-v8-controls-20261231 --repo kaiwen123-yang/SplatGain \
  --pattern SplatGain-v8-residual_fit-plain-11.npz --dir work/one-model
python -B -m experiments.v8_public_weights --check work/one-model/SplatGain-v8-residual_fit-plain-11.npz
```

完整源码树和 PyTorch 可进一步检验键名、形状及加载规则。以该示例为例，从干净的检出根开始。

```bash
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -B - <<'PY'
from pathlib import Path
import torch
from experiments.v8_public_weights import entries, model
from splatgain.v8_weights import load_weights
name = "SplatGain-v8-residual_fit-plain-11.npz"
row, = [r for r in entries() if r["file"] == name]
key = (row["group"], row["kind"], int(row["seed"]))
with torch.device("meta"):
    network = model(key)
load_weights(network, Path("work/one-model") / name, row["sha256"])
network.eval()
print(sum(x.numel() for x in network.parameters()))
PY
```

文件内只有按模型原顺序保存的 float32 数组。清单的 sha256 对应公开 NPZ 的全部字节，source 对应原训练终点的全部字节。两种封装的摘要无须相等。公开前逐数组核对原参数与重新解码结果。不使用普通 pickle 反序列化。网络类、输入结构和手工干预方式也决定结果。不能将后两个系列的同名模型互换，不要用单独的参数文件宣称已复现任何一次地图或时间。

## 训练来源和限制

模型只从 freiburg2_xyz、freiburg2_desk、freiburg3_long_office_household 的原有 60 个拟合窗口和 6 个诊断窗口取得学习或内部评测材料。感谢 J. Sturm、N. Engelhard、F. Endres、W. Burgard 和 D. Cremers 的 [TUM RGB-D Benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)，见[原文](https://cvg.cit.tum.de/_media/spezial/bib/sturm12iros.pdf)及 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。对原始资料做了重采样、三维反投影、数据关联、控制扰动和渲染训练。

未将 VisTa3D、其它受限训练材料、私人走廊或前瞻六段纳入这些权重的训练。这里没有相机表、图片、可逆地图、优化器、设备路径或包含原始数据的存档。实验中还包括 42 个物体与共享变量模型，未纳入本次公开权重。权重存在不能证明模型提升，见[新六段首次分数](V8_TRANSFER.md)。
