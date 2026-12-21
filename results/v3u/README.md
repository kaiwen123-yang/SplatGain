# v3u 复核入口

[研究报告](../../docs/V3U.md) · [决策与数学](../../docs/V3U_METHOD.md) · [研究规划](../../docs/IROS_SYSTEM.md) · [逐项日志](../../logs/2026-12-21.md)

[对比影片 · 3 分 39.75 秒](https://raw.githubusercontent.com/kaiwen123-yang/SplatGain/475ecef433c1261f48f1b822cda8f062481d1ab1/results/v3u/comparison.mp4) · [总表原图](comparison.png) · [媒体摘要](media.csv)

## 先看哪些数字

主组为 joint，pool 为同参池化 MLP。ddd 为直接几何优化，anchor 为重新从空图运行并核对逐像素掩码的同一个 D。snet、tnet 分别是 v3s 和 v3t 的主组，go 是独立 GOFusion。首要判断见[预设验收](verdict.csv)。[总表](comparison.png)的绿色行标识重点查看的方案，不表示胜出。

| 主题 | 证据 | 解释范围 |
|---|---|---|
| 冻结输入 | [历史指纹](references.csv)、[直接重跑](anchors.csv)、[画面核对](panel_check.csv) | 七段真实 TUM 的原始对照时钟和内容。未用新结果替换历史方法 |
| 连续反事实 | [第 5、7 步](branches.csv)、[每组编辑](edits.csv)、[时钟纠偏](clock_check.csv) | 同一初始状态改变首项编辑。主监督以后续 v3t 近似一次策略改进 |
| 网络训练 | [正式组](models.csv)、[训练曲线](curves)、[训练流校准](within_train.csv) | 训练轮换、门槛、权重指纹、真实步数。训练内结果不能当作留出场地 |
| 选择是否正确 | [各选择器](diagnostic.csv)、[同频次重排](permutation.csv)、[分配收益](allocation.csv)、[排序与门槛](foregone.csv)、[各起点](timing.csv) | 用相同动作数量排除简单的介入频次影响。使用未来结果计算的上界不可在线获得 |
| 局部组合 | [机会](combinations.csv)、[后续动作](followup.csv)、[块内存活](block_effects.csv) | 实际改写后，有多少组合变化过复核，何时与初始决定相同 |
| 后续策略 | [延长至 15 步](endogenous.csv)、[所有可读起点](endogenous_summary.csv)、[完全匹配起点](matched_horizon.csv) | 种子 11 在相同前缀换第一次修改，后续均由 v3u 重新决策 |
| 持续末图 | [原始指标](tum.csv)、[场景均值](scene.csv)、[跨场景](macro.csv)、[配对稳定性](paired.csv)、[静态解析对照](analytic.csv) | 主指标为 10 cm 正确率。漏面计错，命中 MAE 不覆盖漏面 |
| 干预时间 | [实际编辑费用](cost.csv)、[首次分叉前](trajectory_effects.csv)、[末图指纹](seals.csv) | 不在分叉后的不同状态上假设相同 UID 仍指同一来源 |
| 找回旧修复 | [目标位](recovery.csv)、[逐项](recovery_cases.csv)、[区域率](region_summary.csv)、[逐场景](region_scenes.csv) | 目标位为普通融合错、v3s 对、v3t 错。通过共同目标集合与强基准直接比较 |
| 边缘及大面 | [成对差](pair_summary.csv)、[逐项](pair_scenes.csv)、[边缘距离](distance.csv)、[逐带](distance_scenes.csv)、[阈值变化](tolerance.csv) | 分开区域内部正确率、贡献和误改。分位区间来自场景重采样 |
| 走廊 | [完整与限点](corridor.csv)、[候选和相机](corridor_receipts.csv)、[干预分布](decisions.csv)、[文件量](map_bytes.csv) | fold 0 合并三次留出。P1/X1 估计相机，未使用独立绝对轨迹真值 |
| 重访 | [局部重放预算](revisit.csv) | 相对同源全量重建的中心差与关联变化覆盖率 |
| 初值控制 | [初值摘要](cold_models.csv)、[曲线](cold_curves)、[持续回放](cold_tum.csv)、[均值](cold_macro.csv) | 同种子、同初始参数、同数据次序。补充控制 |
| 探索性对照 | [初值摘要](contrast_models.csv)、[曲线](contrast_curves)、[持续回放](contrast_tum.csv)、[均值](contrast_macro.csv) | 观察短期诊断后增加的十二对单项差分，不参加原主组判据 |
| 同损失复测 | [模型](repeat_models.csv)、[曲线](repeat_curves)、[逐场景](repeat_tum.csv)、[均值](repeat_macro.csv)、[配对](repeat_paired.csv) | 去机会损失的原序与换序比较，已知开发数据的事后诊断 |
| 完成与清理 | [运行总账](receipt.csv)、[弃用标签](obsolete.csv)、[再生成索引](reclaimed.csv)、[走廊共享](storage_corridor.csv)、[TUM 共享](storage_tum.csv) | 共享范围不计为删除数据。重复读出不是独立样本 |

## 影片阅读

- 00:00 起说明口径。00:07 起显示七段 TUM 的 305 个计划查询。参考缺失的 18 个原位保留。右上角为单帧 10 cm 正确率，右下角为 v3u 相对 v3t 的逐像素变化。浅绿为找回的旧修复，蓝为其余纠正，橙为误改。以种子 11 作图。[逐帧](film_frames.csv)
- 01:23.25 和 01:28.25 重看 v3t 的两个失败例。01:33.25 起分别显示找回旧修复最多、全图净增最多和最少的开发帧。[定格位置](film_focus.csv)
- 01:48.25 起解释走廊留出。01:55.25 起显示三折的 1,158 个查询，每格为 32 × 32 个像素的计数。上排为 v3s、v3t、v3u 和直接几何，下排为 MLP、GOFusion、限点 v3u 和限点直接几何。私有 RGB、深度、位姿和模型不在发布范围。
- 03:31.75 起显示三种子的 fr1 主判断。影片编码为 H.264，1600 × 944，12 fps，共 2,637 帧。播放速度与推理帧率无关。

影片中的公开实拍来自 J. Sturm 等人的 [TUM RGB-D 数据集，IROS 2012](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)，许可为 [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)。使用中做了缩放、拼接、注释和统计可视化。

## 复放边界

[总入口](../../experiments/v3u_queue.sh) 与[各阶段](../../experiments/v3u_stage.sh) 依赖具备原始传感器、历史拟合、查询及相同预编译渲染器的独立工作根。设置 BASE、VT、VS、VR、VQ、VP、V3O、PRIOR、PREV、LAST、OLD，使用 tmux 启动 bash experiments/v3u_queue.sh。正常重放直接生成正确时钟的数据，v3u_retime 仅用于本轮错误派生的迁移及复核，新的空目录不需要这一步。未提供私有权重或数据，公开仓库不足以单独复现私有走廊试验。

本轮实际由各阶段 tmux 会话和同名任务锁执行，依赖完成回执，不设计算截止时间。总入口经 bash -n 检查，未再次从空白工作根重复整轮训练。删除和 GitHub 发布各自另行核验。
