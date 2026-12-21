# SplatGain v3q 实验材料

[完整对比视频](https://raw.githubusercontent.com/kaiwen123-yang/SplatGain/47debb7d63e9533cf744548f32cee273f1d2b610/results/v3q/comparison.mp4) · [现行规划](../../docs/IROS_SYSTEM.md) · [北京时间工作日志](../../logs/2026-12-21.md)

## 看片顺序

- **00:06** 起依次为 fr1/desk、desk2、room、xyz，fr2/desk、xyz 和 fr3/long office household。左上为 TUM 留出实拍，其余七格分别为 v3p 主组、v3q 条件更新、v3p 可变配额、GOFusion、直接联合优化、等参数 MLP 和 v3q 允许少写组。右上角显示当前视角的 10 cm 深度正确率。保留 305 个计划查询中的 18 个无参考位姿空位。
- **01:22** 介绍三次整圈留出。约在 **01:28、02:01、02:32** 开始各圈。每格显示一个 32×32 像素区域的正确率，青色高、红色低，有效参考少于 32 个像素时记为深蓝。左上角只显示相对 v3p 主组的差，青色改善、橙色退化，饱和界为正负 2 个百分点。1,158 个计划查询全部保留，含 6 次定位失败。私人场景仅发布区域计数及汇总，不含原始画面、深度和轨迹。
- **03:04** 为结尾说明。纠错统计相同有效参考像素从错误变正确的数量，误改统计正确变错误的数量。两项均相对 v3p 的 coupled 组。影片用学习种子 11，采用原查询相机，不混入额外重定位。视频 1600×944，12 fps，191.75 秒。播放速度不能代表处理速度。

## 公开图像署名

TUM 图片来自 [TUM RGB-D SLAM Dataset and Benchmark](https://www.cvg.cit.tum.de/data/datasets/rgbd-dataset)。Jürgen Sturm、Nikolas Engelhard、Felix Endres、Wolfram Burgard、Daniel Cremers，[A Benchmark for the Evaluation of RGB-D SLAM Systems](https://www.cvg.cit.tum.de/_media/spezial/bib/sturm12iros.pdf)，IROS 2012，[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)。照片按比例缩放并与地图读出、方法名称及统计共同排版。
