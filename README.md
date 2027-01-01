# SplatGain

面向机器人重访的自研 RGB-D 三维高斯建图。目标是让交付的地图更准确，细结构保留得更好，并在同一台 Jetson Orin NX 上控制计算和存储开销。GOFusion 只作为独立外部系统。

**[当前科研判断](docs/V9_REVIEW.md) · [唯一研究规划](docs/IROS_SYSTEM.md) · [中文交互复查页](results/v8/index.html) · [新办公室录像](https://github.com/kaiwen123-yang/SplatGain/releases/tag/iros-v9-office-20270101) · [当日日志](logs/2027-01-01.md)**

## 当前研究 · 2027-01-01

**[v10 实图交互复查](results/v10/index.html) · [全部 18 节与复算](docs/V10.md) · [联合层实图差值](results/v10/effects.csv)**

A–D 四路、训练侧机会检查、三种子 × 四种模型和封图后读回已完成。改变评价相机会翻转部分修正的方向。联合前景相对本组新底图的 7 px 在 45 个开发条件与种子组合全部改善，过近也全部增加。联合层仍未超过所有匹配控制。以下工作站速度属于早期系统，不可挪到新图上。

[直接撤销遮挡](results/v10/index.html#rear)在期望深度下 15 个开发条件的 10 cm 均改善、过近均减少，按分段射线仅 7 个条件的 10 cm 改善。真实走廊达到了原有前景叠加未能覆盖的位置，两个细结构指标仍有损伤。保持原基线，继续查补背景与恢复细结构。参见[全部回执](results/v10/summary.csv)和[推理参数](https://github.com/kaiwen123-yang/SplatGain/releases/tag/iros-v10-surface-20270101)。

[6 页双栏 PDF](https://github.com/kaiwen123-yang/SplatGain/releases/download/iros-v8-study-20270101/SplatGain-IROS-v8-paper.pdf) · [38 页方法与证据 PDF](https://github.com/kaiwen123-yang/SplatGain/releases/download/iros-v8-study-20270101/SplatGain-IROS-v8-study.pdf) · [源码与校验](docs/study/v8/README.md) · [近期文献核对](docs/study/v8/SOURCES.md) · [逐地图实验](docs/V9.md) · [数据和验收入口](docs/V8_RUN.md)

**完整系统有了质量与速度的实测，稳定同质量十倍仍未通过。** 四段真实办公室录像每轮 418 次写入、81 个评价时刻。先看[第 38 节](docs/V9.md)和[原始时间与质量](results/v9/clock_summary.csv)。

| 工况 | 自研对 GOFusion 的时间比 | 同一组产物的结果和限制 |
|---|---:|---|
| v9 双曝光校正，五对无已知 GPU 重叠的工作站批次 | 8.65 倍 | 10 cm 命中从 65.96% 到 85.23%。八项均值有利，逐段同时通过 5/20。峰值显存多 126 MiB。 |
| v8 提前准备独立录像，七对 | 12.43 倍 | 同文件 20 mm 网格下 5 cm 可见表面 F1 从 59.30% 到 69.91%。显存多 110 MiB，SSIM 下降。 |
| 每条录像独立冷启动，空闲准入，双曝光 | 4.19 倍 | 24 个进程均未观察到并用。八对总耗时相除，单对最高 5.99 倍。另一次共享 GPU 为 4.26 倍。两者都未验证单路在线和 NX。 |
| 共享设备，等待每条交付后再开下一条 / 允许跨录像预读 | 7.59 / 10.96 倍 | [时间与重读](results/v9/series_summary.csv)为两轮整批合计，分别多 80 / 164 MiB。两项各有 2/8 同时通过八项。 |

按[交集复算](results/v9/joint_summary.csv)，前两行四段实验的所有对照方法共 57 个无已知 GPU 干扰的配对，**没有一组同时满足十倍、显存与主存不增加、地图文件不增大、八项质量均值不退步**。

[去掉单条录像](results/v9/recording_sensitivity.csv)后，相对 GOFusion 的两项深度优势仍然存在。与同批原始自研相比，去掉 room 则双曝光的 2 cm 等权增益从 1.326 点变成 .015 点。去掉 desk 后等权外观三项都退步。详情见[第 41 节](docs/V9.md)。

**新合成办公室暴露了不足。** 固定 640 宽和双方读法，10 cm 八组胜，九项综合通过 0/8。写入深度加噪后，2 cm 从领先 13.71 点反转到落后 10.03 点。单侧压低旧面覆盖会增加缺口。增加窄前景会带来新的过近。学习交互的独立贡献仍然不明确。

- [早期提交、Release 和 v7 核验](docs/V8_REVIEW.md) · [v8 完整实验](docs/V8.md) · [v9 推导和实图](docs/V9.md) · [新房间冻结与结果](docs/V9_OFFICE_RESULTS.md)
- [108 份推理权重及校验](docs/V8_WEIGHTS.md) · [公开推理与重读](docs/V8_COLOR.md) · [D57 的实际回执](docs/V8_RUN.md) · [12 月 31 日实验记录](logs/2026-12-31.md)
- [中文视频，先看 02:44 的文件柜](https://github.com/kaiwen123-yang/SplatGain/releases/download/iros-v9-office-20270101/SplatGain-v9-office-depth.mp4) · [TUM 81 个视角](results/v8/VIDEO.md) · [早期的四段重访](results/reel/README.md)

克隆后在浏览器打开 `results/v8/index.html`，可切换同视角的写入噪声、网格、相机和前景层。仅复核已公开统计使用 `python -B -m experiments.v9_verify`。完整历史对象检查加 `--history`，需要完整 Git 历史。

<details>
<summary>12 月 31 日上半程的历史入口</summary>

**[逐位置对照](results/v7/positions.html) · [唯一研究规划](docs/IROS_SYSTEM.md) · [30 日进展](logs/2026-12-30.md) · [逐项核验](results/v7/evidence.html)　·　[历史和科学复核](docs/V3AF_REVIEW.md)　·　[27 日日志](logs/2026-12-27.md) · [28 日日志](logs/2026-12-28.md)　·　[本轮 4 分 10 秒实测影片](results/reel/README.md)　·　[169 秒早期对照](results/v3y/README.md)**

## 当前研究 · 2026-12-31

**[中文交互复查页](results/v8/index.html)**　克隆后用浏览器直接打开。可切换原始或低显存对照、是否排除 GPU 干扰、读图相机、迭代步数、模型、物体和同一批终图。包含退步视角与逐表入口。无需服务器。

[v8 研究预发布](https://github.com/kaiwen123-yang/SplatGain/releases/tag/iros-v8-20261231) · [独立推理与重读](docs/V8_REPLAY.md) · [真实交付图片与反例](results/v8/figures/README.md) · [统计表](results/v8/)

v8 的 TUM 模型在 D57 上有完整四段批处理超过十倍的实测。它仍有峰值显存、错误近面和跨场景反例。实物支撑面和长走廊的离线实验另以自己的地图计算。

**[科学审查](docs/V8_REVIEW.md) · [v8 真实表面与联合更新](docs/V8.md) · [当日日志](logs/2026-12-31.md)**　以重访时的几何、外观和旧面损伤决定取舍。保留原始基线，固定输入后再区分相机、实际写图和读出规则。

</details>

## 12 月 30 日的比较

**[v7 责任分配与窄结构](docs/V7.md)**　走廊固定 X1，原图 25.983%，同一批新旧高斯混合 26.107%、分开 31.483%，加前帧校正 32.550%。过近和漏面降低，过远、颜色与原位损伤未解决。保留基线。见[走廊一页结论](docs/V7_CORRIDOR.md)和第 119 至 120 节。 [进度与判据](docs/IROS_SYSTEM.md)

**[v6 跨视角消元与真实重访](docs/V6.md)**　v6 双确认三种子完成。两个起点 7 px 平均命中 450、397.3，重访净增但漏面增加，3 px 仍接近零。池化未被稳定超过，最终普通起点常驻 10.610 秒，未证实十倍。 [研究表](results/v6/)

**[v5 连续结构与可学习联合消元](docs/V5.md)**　27 个模型已验收训练终点，三轴高斯和多层更新已实际写入，真实重访和学习结构仍有反例。第二轮完整冷启动 3.97 倍，常驻程序另测。保留 v3 和 v4 为基准。[同一视角重绘](results/v5/examples.png) · [数值表](results/v5/)

**[v4 质量优先重构](docs/V4.md)**　v4 本轮已核验完成。D57 四段平均相对全留外部，优化版 11.11 倍，保护版 11.07 倍，各自仅 2/12 逐段逐轮同过八项与十倍。真实走廊保护版净增 21,457，未胜普通注意力。保留 eb513a7 为默认基准。 [上一轮审查](docs/IROS_AUDIT_20261228.md) · [测试索引](docs/EVIDENCE_INDEX_20261228.md)

[直接复跑](docs/NATIVE_EXAMPLE.md)　·　[十个原生推理文件](https://github.com/kaiwen123-yang/SplatGain/releases/tag/iros-native-20261227)　·　[下载主模型](https://github.com/kaiwen123-yang/SplatGain/releases/download/iros-native-20261227/au_joint_11.sgnet)

**[12 月 28 日交接](docs/HANDOFF_20261228.md) · [英文论文工作稿](https://github.com/kaiwen123-yang/SplatGain/releases/download/iros-study-20261228/SplatGain-IROS-study-20261228.pdf) · [增量数值 B](https://github.com/kaiwen123-yang/SplatGain/releases/download/iros-study-20261228/SplatGain-views-20261228-B.zip) · [数据验证](docs/study/revision/README.md)**

四段 TUM 开发序列，418 次写入和 81 个查询。[两套共同前端](docs/V3BT_SYSTEM.md)从原始文件解码、估姿到终图，完整学习程序相对全留 GOFusion 为 12.10 倍与 13.01 倍。两者的三整轮均通过四段平均八项与十倍。对称前端 10 cm 为 83.928% 对 66.033%，过近仍多 0.452 个百分点。较早的[两批重复](docs/V3BM_SPARSE.md)只在六整轮中通过四轮。没有 NX、功耗或真实机器人闭环实测。

[扫描和物体回放](docs/V3BX_SCANS.md)的给定相机六段均值为 88.553% 对 69.653%。普通注意力的 10 cm 六段都略高于联合模型。物体内改善伴随外环损伤，3 像素三点仍为 0/2,330。[回投诊断](docs/V3CA_OBSERVATION.md)把观测缺口与地图表现分开。新[透射积分](docs/V3BZ_CDF.md)降低过近也降低了命中率，保留原程序。

[跨帧推理](docs/V3BY_MIXED.md)原始轨 24 个对照仅通过 1 个。普通注意力和外置解仍能复现部分收益。[第二批 ETH3D](docs/V3BI_TRANSFER.md)自估五段共同分母下，au4 与全留外部 10 cm 均值为 85.305% 与 46.739%，LPIPS 为 .44070 与 .42885，外部另有一段两轨返回不全。[次要检验](docs/V3BW_TRANSFER.md)复用同六段。该批未做同钟比较，不属于上述工作稿与数字包 B。

[本轮首批公开数据](https://github.com/kaiwen123-yang/SplatGain/releases/tag/iros-evidence-20261227-a)覆盖 33,101 行逐视角数值，新增 28,739 行，复算方式和去重说明见[验证记录](docs/study/EVIDENCE_A.md)。

### 2026-12-26 封存基线

**[下载 13 页技术稿](https://github.com/kaiwen123-yang/SplatGain/releases/download/iros-review-20261226/SplatGain-IROS-study-20261226.pdf) · [数值复算与模拟审稿](docs/ROUND_REVIEW.md) · [逐视角数据](https://github.com/kaiwen123-yang/SplatGain/releases/download/iros-review-20261226/SplatGain-v3z-v3ae-numerical-views.zip) · [稿件和程序说明](docs/study/README.md) · [机器可读回执](results/review/recomputed.json)**

下列时间、输入与输出属于三组不同实验。新工作按[规划页首](docs/IROS_SYSTEM.md)执行。

- **给定已有相机。** [原生解析版](docs/V3AB_NATIVE.md)在同一批 TUM 的 399 个写入和 81 个留出视角上，复测进程 1.566 秒对独立 GOFusion 的 61.243 秒，10 cm 正确率 81.10% 对 56.00%。39.11 倍只属于这一输入和配置，不含估姿或板端能耗。[外部保留全部帧](docs/GO_STRESS.md)后，几何提高到 64.52%，SSIM 和 LPIPS 反超原生一步。不能声称全面同质加速。
- **从原始观测开始。** [五组原始 RGB-D 管线](docs/V3AD_SENSOR.md)均写入 418 帧。每 4 对估姿、每 8 对写入的 ORB 方案四段共 8.62 秒、10 cm 正确率 78.40%。这项测量包含离线估姿和文件交付。没有板端在线结果。
- **算法归因。** [学习交互](docs/V3AA.md)对强传感器控制 0 胜 12 负。[来源相机与高斯联立](docs/V3AE_SOURCE.md)在非学习控制中为 81.585%，略低于顺序 81.608%。[历史误面](docs/V3AC_GEOMETRY.md)可部分修复，但细结构和背景仍有冲突。三项科研主张均保留，尚未通过完整判据。

## 打开项目

| 要做的事 | 直接入口 |
|---|---|
| 从已有估计轨迹建一张图，再单独读回 | [命令与所需输入](docs/V3X_REPLAY.md) · [建图](src/splatgain/v3x_map.py) · [读图](src/splatgain/v3x_view.py) |
| 理解持续摄像机和地图的计算 | [有限改图的推导](docs/V3Z_ACTIONS.md) · [条件交互](docs/V3AA.md) · [重访相机控制](docs/V3AA_REVISIT.md) |
| 复核新增场景 | [柜体和机器人大厅](docs/V3W_TRANSFER.md) · [ETH3D](docs/ETH_TRANSFER.md) |
| 复查历史和相邻论文 | [逐阶段证据与反例](docs/IROS_EVIDENCE.md) · [从初始版本到发布附件](docs/V3V_HISTORY.md) · [近期工作与创新边界](docs/V3X_RELATED.md) · [GitHub Releases](https://github.com/kaiwen123-yang/SplatGain/releases) |
| 继续协作 | [项目约定](AGENTS.md) · [运行日志](logs/) · [系统里程碑](docs/IROS_SYSTEM.md#system-milestones) |

<details>
<summary>历史快照、早期工具与合成回放，以下旧行动项已退出当前排期</summary>


**2026-12-26 · 从写入动作回到整图质量**

[唯一研究规划](docs/IROS_SYSTEM.md) · [历史证据与发布记录](docs/V3V_HISTORY.md) · [相机修订](docs/V3V_GRAPH.md) · [多步干预](docs/V3V_VALUE.md) · [整图联合解](docs/V3W_METHOD.md) · [真实重访反例](docs/V3V_REVISIT.md) · [额外公开序列](docs/V3W_TRANSFER.md) · [当日日志](logs/2026-12-26.md)

目标是自研 RGB-D 三维高斯建图，让机器人在重访中获得更准确的地图。三项科研目标按唯一规划第 4 节执行。GOFusion 独立运行，不向自研估计器提供模型或位姿。

- 在四段 fr1 上，原始与平滑修订相机给 DDD 的 10 cm 全分母正确率分别为 66.06% 和 79.56%。后者使用了离线估计的相机。独立的覆盖和透明度实验达到 82.33%，它是看到过近问题后的解析开发对照。
- 同输入的 attention 在原相机和平滑相机均胜过同流程解析更新与等参 MLP。与屏蔽中间求解反馈的对照没有稳定差距。边缘、命中 MAE 与感知质量仍有反例。[原相机判据](results/v3w/solver_original_verdict.csv)和[平滑相机判据](results/v3w/solver_smooth_verdict.csv)均未全过。
- 三折实采中，缩小重算偏差不能保证留出图更准。未验证同资源全面优势、十倍端到端加速、Orin NX 在线部署或独立新场地泛化。

---

**2026-12-26 · v3v 开始复核整体地图质量**

[当前任务与三项科研目标](docs/IROS_SYSTEM.md) · [历史证据和 Release](docs/V3V_HISTORY.md) · [按日实验日志](logs/2026-12-26.md)

最新已完成学习实验为 v3u。12 月 24 日新增指标归档。v3v 先将整帧误差与局部学习贡献分开检验，仍保留直接几何和独立外部系统。新模型、十倍加速和板端收益均待验证。

---

**2026-12-21 · v3u 连续决策、局部组合与选择性回滚**

[唯一规划](docs/IROS_SYSTEM.md) · [完整报告](docs/V3U.md) · [方法与公式](docs/V3U_METHOD.md) · [高清总表](results/v3u/comparison.png) · [观看影片](https://raw.githubusercontent.com/kaiwen123-yang/SplatGain/475ecef433c1261f48f1b822cda8f062481d1ab1/results/v3u/comparison.mp4) · [逐项复核](results/v3u/README.md)

四段 fr1 共同查询，v3u 主组 66.05214%，v3t 66.01274%，v3s 66.05608%，直接法 66.06310%，同参 MLP 66.06933%。主组多纠正、少误改，未同时保住边缘和超过两个强对照。取消机会损失的正差经同损失和重新排列训练复测后仍未形成稳定双优。保持既有研究主线，不升级模型，不作同硬件实时结论。

---

**2026-12-21 · v3t 学习何时介入**

[唯一规划](docs/IROS_SYSTEM.md) · [实验报告](docs/V3T.md) · [方法与公式](docs/V3T_METHOD.md) · [高清总表](results/v3t/comparison.png) · [观看对比影片](https://raw.githubusercontent.com/kaiwen123-yang/SplatGain/708df3db89802d22cd706e07678129a9cfbcad2c/results/v3t/comparison.mp4) · [全部结果](results/v3t/README.md)

四段 fr1 的 10 cm 正确率，主组 66.01274%、直接法 66.06310%、同参 MLP 66.04730%、v3s 66.05608%。主组没有同时保住边缘和降低非边缘误改。三折同轨迹走廊多出的正确像素相对总体数量很少。保留负结果，未升级默认策略，未作实时或 NX 结论。

---

**2026-12-21 · v3s 条件更新与整圈复核**

[唯一研究规划](docs/IROS_SYSTEM.md) · [实验报告](docs/V3S.md) · [方法与论文证据](docs/V3S_EVIDENCE.md) · [对照影片](https://raw.githubusercontent.com/kaiwen123-yang/SplatGain/45bc569a6996141e6cc8bf621819f19a5475d61a/results/v3s/comparison.mp4) · [高清总表](results/v3s/comparison.png) · [完整数据](results/v3s/README.md)

四段 fr1 的全分母 10 cm 正确率为条件模型 66.05608%、直接几何 66.06310%、同参 MLP 66.03987%。相对直接法，边缘改善仍抵不过非边缘损失。走廊修订轨迹上的三折合并结果为 35.94835%，比直接法少 234 个正确像素。当前保持强几何对照，尚无同设备、跨场地或整体学习优势结论。

[此前 v3r 轨迹与交叉实验](docs/V3R.md) · [项目历史索引](results/v3s/inventory.csv) · [工作日志](logs/2026-12-21.md)

---

**2026-12-20 · v3k 抑制共同漂移与多步反事实学习**

[当前 IROS 规划](docs/IROS_SYSTEM.md) · [走廊方法与失败记录](docs/V3K_CORRIDOR.md) · [位置和动作分离](docs/V3K_LEARN.md) · [汇总数据](results/v3k/report.csv) · [日志](logs/2026-12-20.md)

独立构图后，六段源轨迹的起止距离从 17.88–22.61 m 降至 1.56–2.89 m。v3j 原系统的深度 MAE 为 83.73 cm；v3k 主实验为 52.43 cm，追加定位复核后为 49.88 cm。固定主实验相机，v3j 也达到 52.66 cm。GOFusion 在同轨迹上为 61.30 cm，颜色、漏面及总高斯数量更好。多步 Transformer 的持续更新优势依赖场景和投影方式，尚无稳定超越直接规则和等容量 MLP 的证据。所有走廊结果来自一个开发场地，没有独立真值或同机资源优势结论。

![三折闭环与位姿复核，TUM 两种读法](results/v3k/comparison.png)

**上一轮 · 2026-12-20 · v3j 留出整圈建图与跨圈表面验证**

[当前 IROS 规划](docs/IROS_SYSTEM.md) · [三折建图实验](docs/V3J_CORRIDOR.md) · [同预算 Transformer](docs/V3J_LEARN.md) · [数值记录](results/v3j/) · [逐项日志](logs/2026-12-20.md)

每次用另外两圈建图，轮流检验整圈 398、372、388 个视角。共用全程估计轨迹时，v3i、v3j、GOFusion 的深度 MAE 为 70.94、70.44、83.74 cm。v3j 的几何均值有所改善，10 cm 正确率与纹理仍有退化。将目标圈进一步从构图相机估计中隔离后，v3i 与 v3j 为 84.15 和 83.73 cm。限点直接融合、局部更新与逐点数值对照表明，大型注意力模型还没有稳定的独立优势。当前工作优先验证算法，实时性专项后置。

在独立构图相机上，GOFusion 为 92.22 cm，v3j 的深度 MAE 低 9.21%，但画质和点数开销仍落后。两套条件均为单一开发场地，未验证等计算量和能耗。[汇总 CSV](results/v3j/report.csv)

[v3j 整圈隔离的两组对照](results/v3j/comparison.png)

**上一轮 · 2026-12-20 · v3i 三圈走廊、来源撤销与位姿修订**

[现行 IROS 规划](docs/IROS_SYSTEM.md) · [两轮重建与反例](docs/V3I_CORRIDOR.md) · [联合模型和消融](docs/V3I_LEARN.md) · [数值原表](results/v3i/summary.csv) · [日志](logs/2026-12-20.md)

三种方法在同一套修订后的相机上重建。v3h、v3i、GOFusion 的渲染点跨圈错位中位数为 0.296、0.255、0.285 m，深度 MAE 为 59.74、26.09、47.35 cm，PSNR 为 17.48、23.13、20.79 dB。v3i 的主要改善来自位姿修订、分组读图和独立补色。相同表示的直接融合为 26.06 cm，大型 Transformer 尚无独立优势。完整版总点数为 GOFusion 的 7.26 倍。测试限于单一开发场地，没有独立真值，也没有匹配算时。实时优化后置。

[v3i 同圈邻近视角评分](results/v3i/comparison.png)

**历史 · 2026-12-20 · v3h 走廊重建与联合学习**

[现行 IROS 规划](docs/IROS_SYSTEM.md) · [走廊实测](docs/V3H_CORRIDOR.md) · [模型和消融](docs/V3H_LEARN.md) · [数值原表](results/v3h/)

同一条走廊的三圈在地图中更接近了，局部表面误差却增大。固定 3827 次写入与 96 个优化视角，原末态轨和修正轨重建的深度 MAE 为 42.45 和 81.02 cm。GOFusion 在同一修正轨为 56.03 cm。另对 6、12、24 层模型测量实际写回和整族撤销，完整交互没有稳定超过对角组。实时性专项后移。

[v3h 历史评分表](results/v3h/comparison.png)

**2026-12-20 · [IROS 现行规划](docs/IROS_SYSTEM.md) · [v3g 纠错与结果](docs/V3G_AUDIT.md) · [历史证据索引](docs/V3G_INDEX.md) · [结果图](results/v3g/findings.png)**

在既有走廊实录上，保留长间隔约束并做离线图优化，八个采样起点的重访错位中位数为 0.82–2.61 m，原恢复版为 18.54 m。未按修正轨迹重建整图。几何 Transformer 的历史审核在 6 组序列与种子配对中仅 2 组优于同量随机保留，暂不改变默认系统。

**一台 Jetson Orin NX 上，怎样用相同或更少的计算量建出更准确的 3DGS 地图？**

SplatGain aims to build a standalone online RGB-D Gaussian mapping system for embedded robots. GOFusion serves as an independent comparison. The current implementation is a research benchmark.

**[唯一现行规划 · IROS v3](docs/IROS_SYSTEM.md)**　从原始 RGB-D 到相机轨迹、可持续更新的各向异性高斯地图和实时渲染。自研跟踪、建图、结构编辑、联合优化和端侧调度。大型 Transformer 直接参与地图更新。GOFusion 只用于独立对照。尚未完成新系统、NX 部署或性能超越验证。

**七条 TUM 实测 · 2026-12-17**　[两轮对比与视频导读](docs/V3D_FINDINGS.md) · [各自跟踪建图](docs/V3D_AUTONOMOUS.md) · [共用轨迹建图](docs/V3C_SERIES.md) · [287 个有效视角与 18 个缺参考记录](results/v3d/comparison/paired_views.csv) · [当日日志](logs/2026-12-17.md)

**v3 第二阶段 · 2026-12-16**　[离线交互对比](results/v3b/compare.html) · [直观对比与归因](docs/V3B_REPORT.md) · [在线闭环和命令](docs/V3B_SYSTEM.md) · [投影和错误更新](docs/V3B_MAP.md) · [自主跟踪](docs/V3B_TRACK.md) · [延迟学习](docs/V3B_LEARN.md) · [四段等权表](results/v3b/system/macro.csv)。工作站已接通回环改锚、学习写回和异步渲染。desk2 恢复了原来缺失的 154 个跟踪输出，网络的直接收益、完整实时交付与同板优势仍需检验。

**v3 第一阶段 · 2026-12-16**　[实验总报告](docs/V3_REPORT.md) · [可下载的离线交互页](results/v3/report.html) · [七段 TUM 主表](results/v3/system/macro.csv) · [学习模型](docs/V3_LEARN.md) · [外部程序](docs/V3_EXTERNAL.md) · [消费者交付](docs/V3_DELIVERY.md)。

七段自主轨在限幅投影下，C7 加 32 步终态优化将命中深度 L1 的等权均值从 20.94 cm 降到 15.69 cm，但七段漏面都增加。几何 Transformer 已真实写回，尚未稳定胜过 MLP、普通注意力和数值优化。共享工作站上的完整前端仍有严重积压，未在 NX 验证。历史入口保留[两段 TUM 首轮](docs/V3_VALIDATION.md)及[原始启动说明](docs/V3_START.md)。

**短片复核**　[S9 五段实测](docs/S9_REVIEW.md) · [数值交互页，下载后打开](results/s9/compare.html) · [历史和论文方法核查](docs/S9_EVIDENCE.md)。31 种持续设置中，联合求解 12 种直接传递方案的末图 10 cm 都退化。原选区的 2921 个可控新增点在四段 VisTa3D 下一查询上没有一个投影足迹触及物体。短片转为回归和细结构对照。

**既有原型**　自研原型已能只读 RGB-D 完成跟踪、连续更新与 640×480 CUDA 渲染。推荐的实验对照为内部步长 4、每帧新增上限 3072。给定相机时，会议室终态正确率从全格点同上限的 72.87% 提高到 92.74%，自行估计运动时为 92.58%。同时过近误差增加。见[会议室迁移](docs/S1_TRANSFER.md)、[几何宽度对照](docs/S1_LATTICE.md)与[独立 GOFusion 实跑](docs/S0_EXTERNAL.md)。

**上一批**　[S8 六线复核](docs/S8_REVIEW.md)已完成。[离线可交互的逐视角比较](results/s8/compare.html)可下载后直接打开。实采已接入[相机、旧面与新增联合求解](docs/S8_JOINT.md)，[持续反馈](docs/S8_HORIZON.md)显示每批传递局部相机修正会损害末图。[实采学习对照](docs/S8_BRIDGE.md)和[全像素结构监督](docs/S8_GRID.md)尚未证明专用注意力稳定超过解析方法。未替换默认系统。

**工程核验**　[监督与颜色损益](docs/S8_GUARD.md) · [从输入到实际成图](docs/S8_ASYNC.md) · [独立 GOFusion 逐包核对](docs/S8_EXTERNAL.md)。外部诊断使用 S0 旧配准输入，主传感器轨见[Bonn 无动捕重放](docs/S7_SENSOR.md)。[首次办公室确认失败](docs/S2_MODEL.md)仍保留。12 月 17 日 23:59 只记录当时进度，不终止任务。

**复核入口**　[五段逐帧读数与本机回放](docs/S7_VIEWS.md) · [位姿和新增点移植](docs/S7_CROSS.md) · [合成联合求解](docs/S7_COMPETITION.md) · [全像素复算](docs/S7_PHASE.md) · [超时损失](docs/S7_DELIVERY.md) · [两阶段发布](docs/S7_PUBLISH.md) · [S6 离线交互对照](results/s6/compare.html)。公开仓库只含程序和数值，逐帧图像留在本机。

**运行与限制**　[六层模型持续写回及七分支共享渲染](docs/S2_LIVE.md)已在会议室接通纯传感器路径。专用版在该段仍低于 MLP，未替换默认系统。当前快速路径未使用大型 Transformer。[本机训练与容量检查](docs/S2_PREFLIGHT.md)只用 48 个区域，不代表长序列显存。VisTa3D 的 0.256 仍为工作倍率，见[新空间和惯性](docs/S1_METRIC.md)。[原始与参考深度](docs/S1_SUPERVISION.md)及[历史归因](docs/S1_ATTRIBUTION.md)须分别复核。

**运行短片段**　已有六字段纯传感器清单、对应 RGB-D 和完整依赖时，可在配有 CUDA 编译器的 WSL 或 Linux 中运行以下命令。输出目录须尚不存在。查看[清单格式、纯 CPU 模式、断开恢复与速度](docs/S1_STREAM.md)。原始输入与地图保存在本地。

~~~bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -m splatgain.stream --root work --input work/s1/streams01/hall.jsonl --stride 4 --max-additions 3072 --render cuda --output work/s1/hall_demo
~~~

已有完整冻结地图的协作者可使用[四种终态的本地看图程序](experiments/s1_compare.py)并排检查同一视角的原图、渲染和深度误差。外部颜色需要本地渲染桥。使用步骤见[终态复算](docs/S1_LATTICE.md)。

运行以下命令可用公开结果生成离线交互页。调整前景不透明度、切换背景并比较不同结构的新视角误差。请使用新的输出路径。

~~~bash
python3 experiments/s1_viewer.py --output work/S1.html
~~~

**历史原尺度**　B1 为参考基线。四段实采中，B3 主模型相对 B1 的 10 cm 终态净正确射线为 Bonn +79、桌面 +2043、走廊 −37、厨房 +254。同底座建图总耗时增加 1.16% 至 3.11%。以上是原输入条件的记录。后续工作倍率尚无成对计时结论。

具备原始片段和本地归档时，运行 python -B experiments/s1_sequence_viewer.py 生成本地离线回放。可按原时钟查看 128 帧、查询到达前与终态结果及两种平移尺度。图片仅保留在忽略目录。

## B3 共建入口

[主结果和验收](docs/B3_RESULTS.md) · [数学推导](docs/B3_THEORY.md) · [文献对照](docs/B3_RELATED.md) · [开发与复跑](docs/B3_REPLAY.md) · [实验记录](logs/2026-12-15.md)

逐视角保存完整写入和删点分支之间的几何状态转移，拆开估计影响大小和正负方向。先看[重加权对选点的影响](docs/B3_MEASURE.md)，再对照[两个输出的跨场景误差](docs/B3_CALIBRATION.md)和[固定其中一个输出后的真实地图](docs/B3_HEADS.md)。总交叉熵下降，方向项在 10 组中全部变差。固定方向在两条开发片段上的结果相反。

从公开统计生成离线看板只需要 Python 标准库。以下命令在仓库根目录运行，请使用新的输出路径。

~~~bash
python3 experiments/b3_viewer.py --output work/B3.html
~~~

已有实采输入的 Linux / WSL 环境可逐帧复核厨房地图。建图阶段只读 map 帧，完成后核对每次选点与状态。

~~~bash
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python3 experiments/b3_map.py work/b3/extra/vista_b3/sequence.json --trained-on bonn --variant b3_risk --stream --check vista_b3 --out work/b3_kitchen_first
~~~

## B2 共建入口

[结果和阶段判断](docs/B2_RESULTS.md) · [开发与复跑](docs/B2_REPLAY.md) · [数学推导](docs/B2_THEORY.md) · [机制核验](docs/B2_AUDIT.md) · [相关工作](docs/B2_RELATED.md)

仅凭仓库内的统计记录即可生成离线看板。以下命令在仓库根目录执行，输出文件请取新名称。

~~~bash
python3 experiments/b2_viewer.py --output work/B2.html
~~~

已备妥实采文件的 Linux / WSL 环境可以从空地图执行一次门控交互策略。脚本读取建图帧，不读取评价图像或标签。命令中的 vista 是训练权重来源。

~~~bash
python3 experiments/b2_map.py work/real/bonn/sequence.json --trained-on vista \
  --variant route_interaction_fill --stream --out work/bonn_b2_first
~~~

首轮 B2 完整交互策略为 interaction，几何规则对照为 top36_fill，等价加速 B1 为 tiled_b1。请同时核对[质量 CSV](results/b2/quality.csv)、[资源 CSV](results/b2/resources.csv)和[逐事件归因](results/b2/influence.json)。

## 实采平台入口

[运行、验收与实测结果](docs/REAL.md) · [60 个事务](results/real_v1/events.csv) · [核验记录](results/real_v1/checks.json) · [固定协议](docs/REAL_PROTOCOL.md)

无需下载原始数据即可用下列命令生成离线查看器。实拍像素对照需在本地从数据与状态重新生成。

~~~bash
PYTHONPATH=src python3 -m splatgain.real.dashboard results/real_v1/bonn_report.json.gz results/real_v1/vista_report.json.gz --output work/events.html
~~~

## 从这里开始

| 目的 | 入口 |
|---|---|
| 了解方向、决策门槛和计划 | [现行规划](docs/IROS_SYSTEM.md) · [两次复现证据](docs/EVIDENCE.md) |
| 决定先用哪些数据 | [89 条数据集与版本记录、论文划分和可用性](docs/datasets/README.md) · [VisTa3D 四帧核验](docs/datasets/VISTA.md) |
| 直接运行或修改基线 | [B0 协议和成绩](docs/BASELINE.md) · [决策模块](src/splatgain/decision.py) · [GOFusion 存档重放](docs/GOFUSION.md) |
| 推导方法 | [几何、配对风险与投影注意力](docs/THEORY.md) · [流匹配、可微优化与前馈反馈控制](docs/FLOW_CONTROL.md) |
| 检查网络创新 | [注意力结构与等价性](docs/ATTENTION.md) · [条件流对照](docs/FLOW_TOY.md) · [创新边界](docs/NOVELTY.md) · [80 条文献索引](docs/references.csv) |
| 开展协作 | [协作约定](AGENTS.md) · [工作日志目录](logs/) · [首日日志](logs/2026-12-15.md) |

## 五分钟内可尝试的入口

从仓库根目录运行。参考环境为 Python 3.12.10、NumPy 2.4.5、PyTorch 2.8.0+cpu、Pillow 12.2.0。基础回放只需要 NumPy。以下命令适用于已有虚拟环境，或先创建并激活独立的 Python 环境。

~~~sh
python -m pip install -e .
python -m unittest discover -s tests -v
python experiments/paired_scene.py
python experiments/replay_gofusion.py
~~~

学习版在 CPU 运行。若未安装 PyTorch，相关测试会明确跳过。实采重放使用 Linux 或 WSL，建议安装 python -m pip install -e '.[real]'，配合 g++ 与可选的 CUDA 编译器。S1 自主跟踪与各向异性原型同时需要 OpenCV 和 PyTorch。

~~~sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m unittest discover -s tests -v
python experiments/paired_scene.py --learned
~~~

可选脚本 python experiments/attention_toy.py 和 python experiments/flow_toy.py 会重算并写入各自的 results 参考文件，比较前注意查看差异。只读核验使用 unittest 和 paired_scene.py。需要检查公开真实深度时参考 [VisTa3D](docs/datasets/VISTA.md)，首次下载约 0.83 MB。核心测试不会访问网络。

## 现在能复核什么

| 证据 | 当前观察 | 不能推出的结论 |
|---|---|---|
| GOFusion 历史原排序重复运行 | desk 与 office 的选峰像素重合率为 42.36% 和 56.18% | 重新运行同配方不能替代同事件干预 |
| 合成线性位姿扰动 | 学习权重的约束头与外置同权重几何校正 RMSE 均约 0.007225 | 把投影搬进注意力本身没有表现出独立收益 |
| 288 个合成事件，固定 6 个候选、至多加 2 点 | 姿态流的期望策略相对跳过增加 0.783 个百分点，简单混合增加 0.713，但前者也破坏更多旧表面 | 不能证明等时优势，强风险惩罚甚至会导致全部拒绝 |
| 真实薄物体输入 | 一段 4 帧的 21,795 个有参考位置中原始深度缺失 6,022 个 | 单物体输入质量与完整建图成绩需分开 |

## 下一次有效实验

按照[六项并行验证](docs/IROS_SYSTEM.md)继续。优先解决监督冲突、覆盖与细节的权衡。四段开发输入及新增的大厅、会议室均已看过，新系统另留盲测场景。

本仓库只发布可公开的实现、合成结果、历史汇总和来源链接。原始采集、论文全文、设备配置、密钥及本地绝对路径不随仓库发布。每完成一项工作同步记录并推送，不设定时任务。

</details>
