# SplatGain v3n 复核入口

[下载对比视频](https://raw.githubusercontent.com/kaiwen123-yang/SplatGain/main/results/v3n/comparison.mp4) · [统一对照表](comparison.png) · [方法与结论](../../docs/V3N.md) · [项目规划](../../docs/IROS_SYSTEM.md)

H.264，1600 × 944，12 fps，2,301 帧，191.75 秒。

## 怎么看视频

- **00:06** 开始七段实景。顺序为 fr1 的 desk、desk2、room、xyz，fr2 的 desk、xyz 和 fr3 的 long office household。学习组固定种子 11。305 个计划查询中有 18 个缺参考位姿，保留真实照片与空位，不作数值评价。右上角为误差在 10 cm 内的有效参考像素比例，漏面也计错。
- **01:22** 为整圈留出说明，约 **01:28、02:01、02:32** 分别进入三个留出圈。总计 1,158 个查询。左上角是联合编辑相对原版 v3m 的正确率差，颜色映射限制在正负 2 个百分点，青色改善，橙色退化。其余面板为各方法的正确率。每格合并 32×32 像素，深蓝表示有效参考不足 32 个。只公开匿名统计，无私人实拍、绝对深度、地图或相机轨迹。
- **03:04** 总结四分支诊断。下方“纠错”指原版 v3m 在同一参考像素处漏面或误差超过 10 cm，当前版本落在 10 cm 以内。“误改”指相反的变化。它们描述末图的结果差异。原始 v3m 与 GOFusion 均在本轮重新渲染，未重跑其建图器。播放速率与算法耗时无关。

## 读表时的口径

| 代号 | 含义 |
|---|---|
| joint / analytic / mlp | v3n 固定相机主组、即时联合枚举与同参数汇聚 MLP |
| dual / go | 原版 v3m 和独立 GOFusion 封存地图，保留各自原有流程 |
| previous | 旧网络两侧分数套用本轮配对与复核条件，区别于 dual |
| additive / short / nointeraction / shuffled | 单项标签相加、仅第一步、去显式交互预测、错位搭档 |
| free / mlpfree / analyticfree | 仅在测得不利时撤销，保留量随结果变化 |
| noroll / analyticnoroll | 不撤销，实际保留数高于固定撤销组 |
| coupled / coupledmlp / coupledopt | 第一次网络决策或直接法与局部连续求解器联动 |
| planeonly / poseonly | 仅允许连续表面位移、仅允许见证位姿变化 |
| fusion / fusionmlp | 共享参数的两次网络调用与局部连续求解 |
| fusionbase / fusionmlpbase | 保留对应网络初次提议，关闭第二次网络预测 |
| limit_ 前缀 | 走廊限制点数，几何和颜色合计不超过 125 万 |

TUM 的三种子和逐段均值与视频中单一种子分开解释。正式对比同时看正确率、命中 MAE、漏面、截断误差和颜色。方法效果按序列或同状态分支比较，不把多种子、相邻帧或同一走廊三折当成独立物理空间。

## 数据和证据

- [对照复算](references.csv)、[主组模型](models.csv)、[双次复核模型](review_models.csv)、[单项与联合效果的差值](interactions.csv)、[严格同起点复核](matched.csv)。
- [完整场与限点结果](corridor.csv)、[相对 v3m 的纠错和退化](impact.csv)、[主线写入](edits.csv)、[双次决策写入](edits_review.csv)。fold 0 为三折合并。
- [第一折来源](sites_1.csv)、[第二折来源](sites_2.csv)、[第三折来源](sites_3.csv)、[主场共享区间](storage_first.csv)、[复核场共享区间](storage_second.csv)。

- [逐个 TUM 末图](tum.csv)、[逐序列](by_scene.csv)、[开发与训练内](macro.csv)、[成对胜负](paired.csv)、[核对实际写入](accounting.csv)。paired 表中的正值代表被测组改善，loo_min 为每次去掉一个场景后平均改善的最小值。
- [逐像素变化](pixels.csv)、[按场景等权的纠错和误改](mean_pixels.csv)。plain 为常规融合无额外编辑，dual 为对应种子的 v3m。原始观测和全图判断不能直接和稀疏模板混合。
- [相机与配额诊断](diagnosis.csv)。withdrawn 和 helpful_dropped 等以高斯对为单位，命中改善依据当前审核时的信号。tum 表内的初写、撤回与保留量以单个 UID 为单位。

## 数据署名

公开视频中的 TUM RGB-D 来源为 [TUM RGB-D SLAM Dataset and Benchmark](https://www.cvg.cit.tum.de/data/datasets/rgbd-dataset)。Jürgen Sturm、Nikolas Engelhard、Felix Endres、Wolfram Burgard、Daniel Cremers，[A Benchmark for the Evaluation of RGB-D SLAM Systems](https://www.cvg.cit.tum.de/_media/spezial/bib/sturm12iros.pdf)，IROS 2012，[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)。照片等比缩小，另由实验软件生成高斯地图、对比渲染和统计注释。
