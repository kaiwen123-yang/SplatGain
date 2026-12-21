# SplatGain v3t 公开结果

[整图对比表](comparison.png) · [完整影片](https://raw.githubusercontent.com/kaiwen123-yang/SplatGain/708df3db89802d22cd706e07678129a9cfbcad2c/results/v3t/comparison.mp4) · [本轮结论](../../docs/V3T.md) · [方法与时钟](../../docs/V3T_METHOD.md) · [唯一研究规划](../../docs/IROS_SYSTEM.md) · [日志](../../logs/2026-12-21.md)

**判断顺序。** 先查看 [verdict](verdict.csv)、[fr1 整图](macro.csv) 和 [双方配对](paired.csv)，再查 [分区](edge_summary.csv) 和 [距离带](distance.csv)。预设主组为 selective。pool 是等参数汇聚 MLP，DDD（表内 ddd）是直接几何法，snet 与 smlp 分别是 v3s 条件组和汇聚组。已有对照的输入与查询检查见 [references](references.csv)，直接重跑的七段指纹与逐像素掩码均匹配。

| 复核层次 | 文件 | 可以回答的问题 |
|---|---|---|
| 同一起点 | [完整干预](forks.csv)、[同频次置换](assignment.csv)、[排序与时机](gate_diagnostic.csv) | 锁定历史和费用后，选哪个方案、什么时候退回 D 的损失各有多少 |
| 延长时距 | [第 4 至 32 步](extended.csv)、[逐起点](extended_forks.csv) | 选择的效应是否在较长时距保持，完整支持集和可用支持集分开 |
| 模型与曲线 | [训练收据](models.csv)、[18 个新轨迹](curves/index.csv) | 训练次序、权重来源、校准门槛、步数、哈希。每条压缩曲线同时含折内和正式拟合，不发布权重或恢复点 |
| 连续运行 | [单种子](tum.csv)、[逐场景](scene.csv)、[逐场景分区](edge_scenes.csv)、[写图量](cost.csv)、[介入时序](schedule_summary.csv) | 持续更新后能否转化为整图收益，同一结果是否被不同方法复现 |
| 整圈留出 | [完整与限点](corridor.csv)、[实际决策](behavior.csv)、[文件量](map_bytes.csv) | 相同修订轨迹与读出相机下的地图结果，最终高斯数与文件字节并非相同计算量 |
| 重访 | [时间块](loop.csv)、[局部与全量重算](local_replay.csv) | 独立留出匹配的一致性和同一来源下的重建误差。没有独立绝对轨迹真值 |
| 追加保护 | [七段](guard_macro.csv)、[走廊](guard_corridor.csv) | 写入前做双视角投影检查能保护多少已正确区域 |
| 追加时序 | [固定八步](gap_macro.csv)、[逐个结果](gap_details.csv) | 同一网络和门槛下，限制连续两次学习干预的间距。仅用于可持续影响下一状态的 TUM 逐时序协议 |
| 交付 | [数量](receipt.csv)、[媒体校验](media.csv)、[冻结输入](inputs.csv) | 运行数量、条件、重复场、SHA-256 与有效视角，不能把重复视角当新样本 |

## 影片与总表读法

视频为 1600×944，12 fps，2,301 帧，191.75 秒。实际播放速度与设备帧率无关。学习组画面用种子 11，末页全图判定为三种子均值。

- 00:06 开始是 TUM 七段。上排为留出实拍、v3s、v3t 和 GOFusion。下排为直接几何、同参 MLP 及 v3t 相对直接法的两种区域变化。青色表示由错变对，橙色表示由对变错。305 个计划查询中保留 fr2/desk 的 18 个无参考时刻。实拍来自 J. Sturm 等 [TUM RGB-D，IROS 2012](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)，[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)。已缩放、拼版并添加派生计数与颜色标记。
- 01:22.25 起说明整圈协议，约 01:29、02:02、02:33 开始三折留出。上排为 v3s、v3t、直接法、同参 MLP 完整场，下排为 GOFusion 和三个自研限点场。每个单元仅显示 32×32 区域计数。六次失定位均保留。走廊原始图像、深度、相机和私有模型不在公开材料中。
- 03:05.75 起为主判据读数。高清总表 A–G 为持续与单次影响，H–J 为走廊，K–L 为重访，M–Q 为延长观察、空间和时间干预诊断。事后对照不能替换预先确认的主模型。

## 复放

[总队列](../../experiments/v3t_queue.sh) 用于已具备历史输入和预编译依赖的独立新工作根。设置 BASE、VS、VR、VQ、VP、V3O、PRIOR、PREV、LAST、OLD 后从 tmux 执行。生成、校准、训练、实际更新、汇总、影片和核验按完成回执推进，不设计算截止时间。原批次由独立 tmux 会话和同一套阶段脚本运行，提前就绪的模型通过同名锁认领工作。公开复现总入口经过语法检查，没有再次从头重复训练。发布与删除另行核验，另见 [清理收据](reclaimed.csv)。
