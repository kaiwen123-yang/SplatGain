# SplatGain v3o 实验材料

[下载单个对比视频](https://raw.githubusercontent.com/kaiwen123-yang/SplatGain/main/results/v3o/comparison.mp4) · [现行规划](../../docs/IROS_SYSTEM.md) · [本轮记录](../../logs/2026-12-21.md)

## 观看顺序

- **00:06** 进入 TUM。依次为 fr1 的 desk、desk2、room、xyz，fr2 的 desk 与 xyz，fr3 的 long office household。305 个计划查询，18 个缺动捕支持，仍保留空位。原版 v3n、表面组、同步复核、GOFusion、直接联合优化、同参数 MLP、原位等待和留出实拍共同展示。学习组固定种子 11。
- **01:22** 为走廊实验说明。约 **01:28、02:01、02:32** 进入三个留出圈。每一帧按 32×32 像素统计 10 cm 正确率，深蓝表示有效参考少于 32 个像素。左上角用正负 2 个百分点的色阶表示主组相对原版 v3n 的变化，青色为改善，橙色为退化。保留 1,158 个查询中的所有缺定位失败。私人 RGB、绝对深度、地图和相机轨迹不对外公开。
- **03:04** 给出相机和回滚实验的证据边界。播放速率与处理吞吐量无关。影片 1600×944，12 fps，2,301 帧，191.75 秒。
- 下方统计相对 v3n 的像素变化。错误变成正确算纠错，正确变成错误算误改。漏面计错。原流程保留的相同初始相机、同一查询与重新读出的外部基线，不能单独验证真实定位精度。

## 读表代号

| 代号 | 含义 |
|---|---|
| surface / mlp / direct | 预先指定的可变物理组 Transformer、同参数汇聚 MLP、即时直接枚举 |
| joint / dual / go | 原版 v3n、v3m、独立 GOFusion 的封存地图。本次重新读出，不更换外部建图器 |
| pair / blind | 固定两点组，或关闭网络延迟复核 |
| passive / early | 训练时去除额外后续重拟合请求，或仅用第一步 |
| shuffled / local | 错位成员，或移除跨组汇聚 |
| wait / mlpwait / directwait | 允许部分动作在写入前原位等待，不回填。仅在成熟窗口等保留量 |
| trust / mlptrust / directtrust | 按已保留的动作重新估计局部相机，空间交叉验证后决定是否应用 |
| synchronized / mlpsync / directsync | 在复核之前检查相机，并在复核之后按保留集再次估计。走廊只调整局部见证 |
| cap1 / cap5 / cap20 | 中间相机步长控制，仅种子 11，平移和旋转上限一起缩放 |
| dense / densemlp | 额外训练的同射线竞争组，两种模型均保留原架构与预算 |
| limit_ 前缀 | 几何和无深度纹理层合计最多 125 万个高斯，记录共同准入位置 |

## 先验与控制

[封存对照复算](references.csv) · [固定动作的位姿干预](camera.csv) · [审核决定](trust.csv) · [后续时刻验证](trust_validation.csv) · [等量交换](quota_probe.csv)

[训练前缀候选规模](candidates.csv) · [主训练干预](labels.csv) · [同射线压力测试](overlap.csv) · [两因素交叉](crossed.csv) · [主模型](models.csv) · [补充模型](extra_models.csv)

## 署名

公开照片和相应重建来自 [TUM RGB-D SLAM Dataset and Benchmark](https://www.cvg.cit.tum.de/data/datasets/rgbd-dataset)。Jürgen Sturm、Nikolas Engelhard、Felix Endres、Wolfram Burgard、Daniel Cremers，[A Benchmark for the Evaluation of RGB-D SLAM Systems](https://www.cvg.cit.tum.de/_media/spezial/bib/sturm12iros.pdf)，IROS 2012，[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)。照片等比缩放后与派生的地图读出、统计和方法标注排版。
