# SplatGain v3p 实验目录

[下载完整对比视频](https://raw.githubusercontent.com/kaiwen123-yang/SplatGain/5ada4089ea113f7f04d701cbb7ed8ab2bbaa6140/results/v3p/comparison.mp4) · [研究规划](../../docs/IROS_SYSTEM.md) · [北京时间工作日志](../../logs/2026-12-21.md)

## 看片指南

- **00:06** 开始七段 TUM。先是四段 fr1 开发检验，再是三段训练内回放。左上是留出实拍，其余七格为 v3o 固定相机版、v3p 完整模型、冻结相机、GOFusion、直接联合优化、等参数 MLP 和只编辑旧点。画面右上为当前帧 10 cm 深度正确率。共 305 个计划查询，有 18 个无参考位姿，保留空位。
- **01:22** 介绍走廊。约在 **01:28、02:01、02:32** 切入第 1、2、3 圈。每圈用其余两整圈建图，含 6 个定位失败的查询均保留。左上是 v3p 减去 v3o 的差值，青色改善，橙色退化，色阶限制在正负 2 个百分点。其余为各自的区域正确率，青色高、红色低，深蓝为有效参考像素少于 32 个。私有场景只公开 32×32 像素统计，不展示实拍、绝对深度或位姿。
- **03:04** 总结计分口径。联合组、冻结组的纠错和误改都相对 v3o 固定相机版。学习方法固定种子 11。时长 191.75 秒，1600×944，12 fps。播放速度与建图速度无关。

## 如何读数据

| 代号 | 运行内容 |
|---|---|
| coupled、direct、mlp | 预定 Transformer、同方程解析控制、等参数 MLP |
| surface、synchronized、go | v3o 固定相机、v3o 同步复核、外部 GOFusion |
| plain、motion | 常规融合、仅接收直接法最终的局部位姿修正 |
| freeze、mlpfix、directfix | 同样的结构配额，关闭相机移动 |
| old、mlpold、directold | 把相同写入总量都交给旧点，不增加策略子点 |
| shared、sharedmlp | 回放直接法提案阶段和保留阶段的同一相机修正 |
| blind、static、local | 只按实测复核、固定求解权重、关闭跨组注意力 |
| short、noexchange | 只用第 4 步监督、去掉等量更换其他位置的监督 |
| revisit、revisitmlp | 双方轨迹合并后，同数据、同顺序、同更新数的追加训练 |
| freebirth、guard | 只放开旧点与子点的配额，或只增加其他区域的相机检查 |
| adaptive、flexdirect、flexmlp | 同时启用可变配额与空间检查的 Transformer、直接法、MLP |
| limit_ 前缀 | 走廊几何加无深度颜色层最多 125 万个高斯 |

预设主比较是完整 Transformer 对解析直接法与等参 MLP。追加训练和可变配额实验是后续诊断。所有处理均在 D57 上完成。当前是离线算法实验，不涉及平台实时性。

## 图像与数据署名

公开图像来自 [TUM RGB-D SLAM Dataset and Benchmark](https://www.cvg.cit.tum.de/data/datasets/rgbd-dataset)。Jürgen Sturm、Nikolas Engelhard、Felix Endres、Wolfram Burgard、Daniel Cremers，[A Benchmark for the Evaluation of RGB-D SLAM Systems](https://www.cvg.cit.tum.de/_media/spezial/bib/sturm12iros.pdf)，IROS 2012，[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)。原图缩放、排版并附加了派生的地图读出与测量信息。
