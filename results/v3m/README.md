# v3m 对照材料

[观看或下载单个对比视频](https://raw.githubusercontent.com/kaiwen123-yang/SplatGain/main/results/v3m/comparison.mp4) · [对照表](comparison.png) · [完整研究报告](../../docs/V3M.md) · [研究规划](../../docs/IROS_SYSTEM.md) · [实验记录](../../logs/2026-12-20.md)

## 视频导读

- **00:06**　七段 TUM 按 fr1 的 desk、desk2、room、xyz，fr2 的 desk、xyz，fr3 的 long office household 排列。305 个计划查询中 18 个缺少参考位姿，保留对应空位。每个查询并排展示实拍、v3m、原版 v3l、直接规则、等参数 MLP、GOFusion。学习模型展示固定种子 11。该序列结果与三种子平均值分开解读。
- **01:22**　解释走廊局部统计。**01:28、02:01、02:32** 依次进入三个留出圈，涵盖 1,158 个查询。热图以有效参考深度作分母，深蓝表示该格有效参考少于 32 个。右下角是相对原始 v3l 的正确率变化，正负两端在 2 个百分点截断。青色改善，橙色退化。每帧下方分别列出纠错与误改的像素数。私人 RGB、绝对深度、点云和相机轨迹没有公开。
- **03:04**　走廊结论。影片保留采样顺序，播放速度与推理性能无关。H.264，1440 × 960，12 fps，2,301 帧，191.75 秒。

## 定义

纠错指原版 v3l 漏面或绝对误差大于 10 cm，而 v3m 的预测落在 10 cm 内。误改指相反变化。这里描述两张末图的差异，无法单凭该统计将因果归属分给某一次动作。[走廊逐折指标](corridor.csv)中的 trace 是原版 v3l，v3l 是旧网络接入本轮选点和复核后的控制，dual 是本轮主组。[像素变化](impact.csv)统一对照 trace。[动作数](edits.csv)区分执行、放弃、撤销以及最终保留的来源变化。

## 读取证据

- [TUM 全部地图](tum.csv)、[逐段](by_scene.csv)、[分组](macro.csv)、[配对差](paired.csv)、[复核开关](review_effect.csv)。配对差和复核开关的正值均代表改善。source_rule 为上一版原节奏直接规则，direct 为 v3m 同节奏控制。旧版原节奏不与新版本混合计算等预算优势。
- [单动作标签](probes.csv)、[模型](models.csv)、[训练后判断力](identify.csv)、[七段原版复算](controls.csv)、[三折原版复算](reference_folds.csv)。训练后探测分段及合并结果属于机制诊断，不是新空间的外部验证。
- [分折候选一](surface_1.csv) · [分折候选二](surface_2.csv) · [分折候选三](surface_3.csv) · [服务器共享区间核对](storage.csv)

## 署名

视频内的公开实拍和派生重建使用 [TUM RGB-D SLAM Dataset and Benchmark](https://www.cvg.cit.tum.de/data/datasets/rgbd-dataset)。Jürgen Sturm、Nikolas Engelhard、Felix Endres、Wolfram Burgard、Daniel Cremers，[A Benchmark for the Evaluation of RGB-D SLAM Systems, IROS 2012](https://www.cvg.cit.tum.de/_media/spezial/bib/sturm12iros.pdf)，[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)。照片等比缩放，加入多方法渲染和评测文字。
