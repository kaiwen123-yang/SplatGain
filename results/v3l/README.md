# SplatGain v3l 实验材料

[对比视频](https://raw.githubusercontent.com/kaiwen123-yang/SplatGain/main/results/v3l/comparison.mp4) · [完整对照表](comparison.png) · [方法、误差和限制](../../docs/V3L.md) · [逐项记录](../../logs/2026-12-20.md)

## 观看顺序

- **00:06** 起按 fr1 的 desk、desk2、room、xyz，再按 fr2 的 desk、xyz 和 fr3 的 long office household 展示。共 305 个计划查询，18 个缺失参考的查询保留空位。各模型展示种子 11 的实际渲染。右上角的百分比使用全部有效参考深度作分母。
- **01:22** 进入整圈留出说明。约 **01:28、02:01、02:32** 分别进入三折热图。青色代表多数有效参考像素深度误差在 10 cm 内，红色相反。深蓝表示该格的 1,024 个像素中有效参考不足 32 个。每个查询都有一帧，6 次定位缺失保留失败值。只公开聚合正确率，不含私人 RGB、绝对深度或轨迹。
- **03:04** 给出结论。整片为 H.264，1440 × 960，12 fps，2,301 帧，191.75 秒。按查询序号回放，播放速度与算法速度无关。

## 复核

- [逐段](by_scene.csv)、[每张末图](tum.csv)、[按集合等权](macro.csv)和[配对差](paired.csv)包含严格主比较和探索性的选点、动作交换。配对差的正数一律表示 trace 更好。共同时间及模型证据在 [TUM 外部输入](external.csv)、[封存记录](seals.csv)和[模型](models.csv)。
- 走廊的[完整场](corridor.csv)和[限点场](limited.csv)按折报告。fold 0 汇总所有查询。请同时阅读 [GOFusion 重建凭证](go_corridor.csv)、[实际动作](edits.csv)、[点数准入](admission.csv)及[外观复算](colour.csv)。
- [单动作替换](traces.csv)、[联合编辑的延迟效应](effect.csv)、[逐段延迟结果](horizon.csv)和 [TUM 像素变化](footprint_tum.csv)回答不同问题。三折对应 footprint_1 至 footprint_3。边界压力测试见 boundary_1 至 boundary_3、gaps_1 至 gaps_3 以及 [near.csv](near.csv)。

## 数据署名

片中公开照片来自 [TUM RGB-D SLAM Dataset and Benchmark](https://www.cvg.cit.tum.de/data/datasets/rgbd-dataset)。作者为 Jürgen Sturm、Nikolas Engelhard、Felix Endres、Wolfram Burgard 和 Daniel Cremers，见 [A Benchmark for the Evaluation of RGB-D SLAM Systems, IROS 2012](https://www.cvg.cit.tum.de/_media/spezial/bib/sturm12iros.pdf)。数据按 [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) 使用。这里将留出图像等比缩小，与使用其他帧建图后的渲染和派生指标排版为视频。各项实验解释与原作者无关。
