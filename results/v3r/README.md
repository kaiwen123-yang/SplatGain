# SplatGain v3r 实验材料

[完整视频 · 4 分 55 秒](https://raw.githubusercontent.com/kaiwen123-yang/SplatGain/95623f4c1a28e9d8c9d96d1d261299b065e76ec8/results/v3r/comparison.mp4) · [单张对照总表](comparison.png) · [实验报告](../../docs/V3R.md) · [唯一研究规划](../../docs/IROS_SYSTEM.md) · [工作日志](../../logs/2026-12-21.md)

**最有用的对照在 [trajectory_effect.csv](trajectory_effect.csv) 第一行。** 两套地图都使用 v3q 更新器和相同的新查询相机，重新建图使 10 cm 正确率提高 1.81539 个百分点。然后在相同修订轨迹和相同查询相机下比较 v3r 与 v3q，正确像素只相差 20 个。[逐折分解](decomposition.csv) 和 [共同读出](corridor.csv) 保留了全部条件。

## 怎样看视频

- **00:06** 起按 fr1/desk、desk2、room、xyz 和 fr2/desk、xyz、fr3/long office household 依次播放。上排为 TUM RGB-D 实拍、v3q、v3r 和 GOFusion，下排为直接法、MLP 和两种像素差异。青色表示修正，橙色表示损坏。TUM 的 305 个计划查询有 18 个缺参考位姿，片中标明，287 个参与评分。
- **01:22** 介绍整圈留出。约 **01:29、02:02、02:33** 进入三个圈。上排前三格固定 v3q 原场替换定位，第四格使用修订轨迹重建 v3q。下排四格全用同一修订轨迹和新读出。下方两个差值分别衡量重建和更新器变化。
- **03:06** 介绍三圈连续场，**03:12** 起可看完整路线。所有三圈都参加建图，读出仍用未写入的查询图像。同路段覆盖与整圈留出分开计分。私人走廊只显示每 32 × 32 像素的命中统计，不公开原图、深度、轨迹或完整私有场文件。
- **04:48** 汇总四段开发回归。影片中学习组固定种子 11，总表中的 TUM 学习组平均种子 11、29、47。逐帧播放速度与设备耗时无关。

TUM RGB-D 图像来自 J. Sturm 等，*A Benchmark for the Evaluation of RGB-D SLAM Systems*，IROS 2012。[数据集与作者](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)。视频对原始画面进行了缩放、并排标注和派生比较。

## 分组和读数

| 代号 | 口径 |
|---|---|
| P0、P1 | 旧轨迹建图、修订轨迹从原始 RGB-D 重建 |
| X0、L0 | 原查询相机、旧图上的 v3q 局部重定位 |
| G1、X1 | 修订图重定位、再用上一张非查询观测做局部配准 |
| inside | 三圈联合建图后的同路线检查，用非查询里程计插值 |
| joint、direct、mlp | v3q 的 Transformer、直接法和 MLP，保留原求解器 |
| ttt、ddd、mmm | v3r 统一再线性化求解器，分别全部采用 Transformer、直接法和 MLP |
| 混合三字母 | 依次表示位置和初始费用类别及复核、同费用动作、连续求解参数。比如 dtd 仅把直接法的动作换成 Transformer |
| reviewd、reviewm | 固定 ttt 提案，仅替换复核器，更新后重新评价完整地图 |
| limit_ | 共享旧点准入，旧高斯、新结构和仅供颜色的高斯合计不超过 125 万点 |
| go、plain | 外部 GOFusion 与普通融合。外部控制保留自身的写入和优化过程 |
| fold=0 | 合并三折有效像素，点数按三折平均。各折来自同一路线 |
| fold=all | 三圈全部建图，单张地图。未计入 fold=0 |

10 cm 正确率以有效参考深度为分母，包含漏面。MAE 仅统计有预测命中的位置。走廊参考范围为 0.3 至 8 米。近、中、远分别截至 2 米、2 到 4 米和大于 4 米。走廊六个未定位查询返回空白并计分。每个成熟窗口的真实维护写入为 64 行，复核保留 48 行。TUM 每段最后一个缺完整复核观测的窗口保留 64 行，另列预算。

## 证据索引

| 问题 | 数据 |
|---|---|
| 输入和原对照能否复现 | [75 份原场](references.csv) · [相机修订](revision.csv) · [定位](localization.csv) · [三圈图](all_graph.csv) |
| 三项预设检验 | [主组](primary.csv) · [逐场景](by_scene.csv) · [配对和删帧](paired.csv) · [预算](cost.csv) |
| 末图纠错和误改 | [逐配置](tum.csv) · [像素配对](pixels.csv) · [深度分带](depth.csv) · [地图与权重指纹](seals.csv) |
| 相同历史后是否持续有效 | [起点](prefixes.csv) · [逐次记录](horizons.csv) · [干预](interventions.csv) · [分段汇总](matched.csv) · [等权均值](matched_macro.csv) |
| 为什么落后 | [末图分解](effects.csv) · [第 4 帧](effects_h4.csv) · [第 8 帧](effects_h8.csv) · [走廊分解](effects_folds.csv) · [共同选择](overlap.csv) |
| 旧场和重建的公平对照 | [旧场](control.csv) · [新场](corridor.csv) · [同路段](coverage.csv) · [字段校验](fields.csv) · [外部场](gofusion.csv) · [外部连续场](all_gofusion.csv) |
| 复核会不会留下有害动作 | [候选清单](inventory.csv) · [决策](decisions.csv) · [只换复核](review.csv) · [提案和保留量](review_budget.csv) |
| 闭环是否可靠 | [留出匹配](loop.csv) · [时间块](loop_blocks.csv) · [内部验证](gate.csv) · [逐块决策](gate_choices.csv) |
| 完整性 | [运行清单](receipt.csv) · [媒体尺寸和摘要](media.csv) · [服务器复用](storage.csv) · [复现入口](../../experiments/v3r_queue.sh) |

复现入口依赖 D57 已存在的私有传感器、独立里程计、v3q 权重及 GOFusion 程序，所有输入根目录通过环境变量给出。先使用干净的私有输出目录，在 tmux 内执行 `bash experiments/v3r_queue.sh`。脚本按依赖继续，无完成时限。它不会发布私人数据、管理凭据或自动覆盖已有实验根目录。工作日志另记分阶段实跑与收尾验证。
