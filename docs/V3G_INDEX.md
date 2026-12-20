# SplatGain 历史证据索引

[现行规划](IROS_SYSTEM.md) · [本轮复核与实验](V3G_AUDIT.md) · [v3g 数值](../results/v3g/)

这是 2026-12-20 接手时 [497cc64](https://github.com/kaiwen123-yang/SplatGain/tree/497cc6457c9277f863dc403c366b1d071d6eafaa) 的 159 个 docs 条目。下列链接打开工作区对应文件，固定版本见快照。旧行动项只追溯历史。

当时的 2134 个跟踪文件含 1290 个结果、379 个实验文件、186 个测试文件、109 个源码文件、159 个资料文件、6 份日志和 5 个根文件。文件数与独立实验次数不同。主分支历史起点 [5c364e8](https://github.com/kaiwen123-yang/SplatGain/commit/5c364e8f7d959d2c6413ea5d6be9c1ef4f46533c)。查询 GitHub Releases 和 tags 均为空。早期 release 脚本生成的是脱敏结果，本机交接包另存。

## 日志与运行记录

[2026-12-15](../logs/2026-12-15.md) · [2026-12-16](../logs/2026-12-16.md) · [2026-12-17](../logs/2026-12-17.md) · [2026-12-18](../logs/2026-12-18.md) · [2026-12-19](../logs/2026-12-19.md) · [2026-12-20](../logs/2026-12-20.md)

## 结果目录

[b2 (26)](../results/b2/) · [b3 (25)](../results/b3/) · [real_v1 (6)](../results/real_v1/) · [s0 (3)](../results/s0/) · [s1 (48)](../results/s1/) · [s2 (16)](../results/s2/) · [s3 (30)](../results/s3/) · [s4 (56)](../results/s4/) · [s5 (82)](../results/s5/) · [s6 (105)](../results/s6/) · [s7 (19)](../results/s7/) · [s8 (84)](../results/s8/) · [s9 (42)](../results/s9/) · [v3 (411)](../results/v3/) · [v3b (164)](../results/v3b/) · [v3c (77)](../results/v3c/) · [v3d (69)](../results/v3d/) · [v3e (7)](../results/v3e/) · [v3f (14)](../results/v3f/)

[attention_toy](../results/attention_toy.json) · [flow_toy](../results/flow_toy.json) · [gofusion_replay](../results/gofusion_replay.json) · [paired_learned](../results/paired_learned.json) · [paired_scene](../results/paired_scene.json) · [vista_sample](../results/vista_sample.json)

## 规划沿革

- [SplatGain](IROS_PLAN.md) · `IROS_PLAN.md`
- [SplatGain 面向 IROS 的自研三维高斯建图系统](IROS_SYSTEM.md) · `IROS_SYSTEM.md`
- [SplatGain](PLAN.md) · `PLAN.md`
- [SplatGain 面向 IROS 的创新研究规划](archive/IROS_PLAN.md) · `IROS_PLAN.md`
- [SplatGain 总体规划](archive/PLAN.md) · `PLAN.md`

## 早期方法与测量

- [候选区外参考与有符号交叉注意力](ATTENTION.md) · `ATTENTION.md`
- [B0 · 冻结候选的配对射线基线](BASELINE.md) · `BASELINE.md`
- [Bonn 静态短段与 Leica 独立查询深度](BONN_INPUT.md) · `BONN_INPUT.md`
- [真实地图事件的配对指标](EVENT_METRICS.md) · `EVENT_METRICS.md`
- [从两次高斯建图复现到可检验的写入决策](EVIDENCE.md) · `EVIDENCE.md`
- [SplatGain 数学模型 II · 条件生成、优化与前馈反馈](FLOW_CONTROL.md) · `FLOW_CONTROL.md`
- [位姿双峰分布的条件流小实验](FLOW_TOY.md) · `FLOW_TOY.md`
- [GOFusion 短片段的留出评分与选峰重复性](GOFUSION.md) · `GOFUSION.md`
- [SplatGain 的研究边界与反证](NOVELTY.md) · `NOVELTY.md`
- [B1 · 实采高斯地图更新实验平台](REAL.md) · `REAL.md`
- [B1 · 实采逐次写入评测协议](REAL_PROTOCOL.md) · `REAL_PROTOCOL.md`
- [SplatGain 数学模型 I · 观测、动作与受约束注意力](THEORY.md) · `THEORY.md`
- [VisTa3D 真实 RGB-D 序列输入](VISTA_INPUT.md) · `VISTA_INPUT.md`

## B2

- [B2 · 写入、首越阈值与优化分别怎样影响单删总和](B2_AUDIT.md) · `B2_AUDIT.md`
- [B2.1 · 资源再分配的探索性检验](B2_EXTENSION.md) · `B2_EXTENSION.md`
- [容量门控与开发外检查 · B2.2](B2_HOLDOUT.md) · `B2_HOLDOUT.md`
- [B2 · 共享射线上的动作交互与预算选择](B2_RELATED.md) · `B2_RELATED.md`
- [B2 开发、重放与验收](B2_REPLAY.md) · `B2_REPLAY.md`
- [B2｜高斯交互能否改善受限预算下的在线建图？](B2_RESULTS.md) · `B2_RESULTS.md`
- [B2 · 把一批高斯当作相互影响的写入动作](B2_THEORY.md) · `B2_THEORY.md`

## B3

- [B3｜模型能分清补回与破坏吗？](B3_CALIBRATION.md) · `B3_CALIBRATION.md`
- [B3｜方向损失更大，去掉方向预测就能改善地图吗？](B3_HEADS.md) · `B3_HEADS.md`
- [B3｜同一批写入，换一种视角分布后还值得保留吗？](B3_MEASURE.md) · `B3_MEASURE.md`
- [B3 · 高斯贡献、成对监督与跨视角归一化的文献依据](B3_RELATED.md) · `B3_RELATED.md`
- [B3 共建指南 · 从 B1 快照到逐视角监督、地图质量与在线成本](B3_REPLAY.md) · `B3_REPLAY.md`
- [B3｜高斯贡献、跨视角监督与真实建图结果](B3_RESULTS.md) · `B3_RESULTS.md`
- [B3｜先确定要对哪一种视角分布负责，再定义单点贡献](B3_THEORY.md) · `B3_THEORY.md`

## S0

- [GOFusion 独立运行与冻结地图评分](S0_EXTERNAL.md) · `S0_EXTERNAL.md`

## S1

- [S1 三维实验 · 相机偏差和整块地图偏差能否分开](S1_ANISOTROPIC.md) · `S1_ANISOTROPIC.md`
- [一次选点的后果，如何被后续拓图放大](S1_ATTRIBUTION.md) · `S1_ATTRIBUTION.md`
- [低透明度暂存和延后写入能否修复基础拓图的反号](S1_BUFFER.md) · `S1_BUFFER.md`
- [S1 同一批 640×480 输入下的 CPU 更新成本](S1_COST.md) · `S1_COST.md`
- [从错位、误删和反号推导下一次地图更新](S1_DECISION.md) · `S1_DECISION.md`
- [改一次和连续改四次，哪些影响能留到下一视角](S1_DELAY.md) · `S1_DELAY.md`
- [S1 全分辨率新点预算对照](S1_DENSITY.md) · `S1_DENSITY.md`
- [从前景缩小到延迟反馈](S1_FEEDBACK.md) · `S1_FEEDBACK.md`
- [S1 缩小前景高斯会修好多少射线](S1_FOOTPRINT.md) · `S1_FOOTPRINT.md`
- [B2 门控不触发，强制调用网络有用吗](S1_GATE.md) · `S1_GATE.md`
- [S1 在 640×480 输入和输出下从空图持续建图](S1_HIRES.md) · `S1_HIRES.md`
- [S1 跨帧结构编辑实验](S1_HISTORY.md) · `S1_HISTORY.md`
- [实采四帧对照　历史能补回多少表面](S1_HISTORY_REAL.md) · `S1_HISTORY_REAL.md`
- [同一份 640×480 输入，如何分配高斯](S1_LATTICE.md) · `S1_LATTICE.md`
- [新空间的平移尺度与检索检验](S1_METRIC.md) · `S1_METRIC.md`
- [用历史证据选择可撤回的高斯更新](S1_PATCH.md) · `S1_PATCH.md`
- [只读取两个历史视角，应该选哪两个](S1_RETRIEVAL.md) · `S1_RETRIEVAL.md`
- [S1 尺度复核 · 不估计运动，只检验相邻观测能否对齐](S1_SCALE_CHECK.md) · `S1_SCALE_CHECK.md`
- [相机平移尺度改变了 VisTa3D 上的策略排名](S1_SCALE_REPLAY.md) · `S1_SCALE_REPLAY.md`
- [S1 从空图持续写入 RGB-D 高斯](S1_SEEDMAP.md) · `S1_SEEDMAP.md`
- [S1 只有传感器的输入、短时失跟和断点续建](S1_STREAM.md) · `S1_STREAM.md`
- [同一张地图换一份深度评分，更新收益会反号吗](S1_SUPERVISION.md) · `S1_SUPERVISION.md`
- [S1 各向异性高斯的 CPU 与 CUDA 分块渲染](S1_TILED.md) · `S1_TILED.md`
- [S1 从原始 RGB-D 估计相机运动](S1_TRACKING.md) · `S1_TRACKING.md`
- [会议室迁移检查 · 不改变步长或新增上限](S1_TRANSFER.md) · `S1_TRANSFER.md`
- [从一条射线推导 SplatGain Transformer](S1_TRANSFORMER.md) · `S1_TRANSFORMER.md`
- [同一个实采视角，何时给地图打分会改变结论](S1_VIDEO_AUDIT.md) · `S1_VIDEO_AUDIT.md`

## S2

- [同一条射线在两个分辨率上为何给出相反标签](S2_ALIGNMENT.md) · `S2_ALIGNMENT.md`
- [在同一批新生高斯上改变几何参数](S2_GEOMETRY.md) · `S2_GEOMETRY.md`
- [六层区域操作进入传感器建图](S2_LIVE.md) · `S2_LIVE.md`
- [六层模型如何控制新生点](S2_MODEL.md) · `S2_MODEL.md`
- [本机六层训练入口与用卡判断](S2_PREFLIGHT.md) · `S2_PREFLIGHT.md`
- [三天批次的实验登记](S2_PROTOCOL.md) · `S2_PROTOCOL.md`
- [测量可信度与同射线冲突](S2_SUPPORT.md) · `S2_SUPPORT.md`

## S3

- [用批内前后证据控制放宽](S3_BALANCE.md) · `S3_BALANCE.md`
- [分开核查轨迹来源和旧地图写回](S3_BRIDGE.md) · `S3_BRIDGE.md`
- [如何在写入之前约束放宽动作](S3_BUDGET.md) · `S3_BUDGET.md`
- [首批放宽的独立干预](S3_FIRST.md) · `S3_FIRST.md`
- [自主估姿、真实写回与种子分歧](S3_LIVE.md) · `S3_LIVE.md`
- [第一批的放宽判断应对多小的负值敏感](S3_MARGIN.md) · `S3_MARGIN.md`
- [专用注意力是否真正用到邻区](S3_MODEL.md) · `S3_MODEL.md`
- [四个开发空间的三项诊断](S3_PROTOCOL.md) · `S3_PROTOCOL.md`
- [四空间复核与区间监督](S3_SCORES.md) · `S3_SCORES.md`
- [整批改动的归属与 Bonn 的首批退化](S3_TRACE.md) · `S3_TRACE.md`

## S4

- [前两阶段开发验收记录](S4_ACCEPTANCE.md) · `S4_ACCEPTANCE.md`
- [实际写回后，传感器和独立参考是否一致](S4_AUDIT.md) · `S4_AUDIT.md`
- [直接路径的全动作物理尺度限制](S4_BOUNDED.md) · `S4_BOUNDED.md`
- [直接读取观测与低频试渲染](S4_DIRECT.md) · `S4_DIRECT.md`
- [可见性方向、测量分层与位姿敏感性](S4_GRAPH.md) · `S4_GRAPH.md`
- [漏面损害的长尾和输出尺度](S4_LINKS.md) · `S4_LINKS.md`
- [五段自主轨迹与同时间预算复核](S4_LIVE.md) · `S4_LIVE.md`
- [第三批实验登记与验收口径](S4_PROTOCOL.md) · `S4_PROTOCOL.md`
- [六类风险、有向注意力与格内读出](S4_RISK.md) · `S4_RISK.md`
- [总量占比版的注意力因果检验](S4_ROUTES.md) · `S4_ROUTES.md`
- [独立动作的分层监督与延迟效应](S4_TARGETS.md) · `S4_TARGETS.md`

## S5

- [监督反转与终态改善来自哪一部分](S5_AUDIT.md) · `S5_AUDIT.md`
- [同预算复跑与终态代价](S5_BUDGET.md) · `S5_BUDGET.md`
- [预测纠错价值，避免整格替换](S5_CORRECTION.md) · `S5_CORRECTION.md`
- [延长训练与限制放宽寿命](S5_DURATION.md) · `S5_DURATION.md`
- [困难格中的动作查询与等参数细化](S5_EXPERT.md) · `S5_EXPERT.md`
- [C1–C3 连续写回、时间和失效机制](S5_LIVE.md) · `S5_LIVE.md`
- [难点筛选的命中率与独立参考上限](S5_OPPORTUNITY.md) · `S5_OPPORTUNITY.md`
- [困难区域干预的事前登记](S5_PROTOCOL.md) · `S5_PROTOCOL.md`
- [困难区域研究复核](S5_REVIEW.md) · `S5_REVIEW.md`
- [只用局部网络选区，按相同预算构造表面证据](S5_SELECTION.md) · `S5_SELECTION.md`
- [同一编辑在到达地图和完整地图上的标签](S5_TARGETS.md) · `S5_TARGETS.md`

## S6

- [已部署选择的全分辨率反号与覆盖](S6_AUDIT.md) · `S6_AUDIT.md`
- [相同上线时间的最新可用地图](S6_BUDGET.md) · `S6_BUDGET.md`
- [从可能修复量转向实际提案的边际增益](S6_CALLS.md) · `S6_CALLS.md`
- [拆分“可改、改了、有用”三个条件](S6_CEILING.md) · `S6_CEILING.md`
- [已冻结轨迹上的调用价值验证](S6_FIXED.md) · `S6_FIXED.md`
- [自主轨迹、按需取证和续期规则实跑](S6_LIVE.md) · `S6_LIVE.md`
- [从一个格的状态改到同一高斯的三视角证据](S6_PROBE.md) · `S6_PROBE.md`
- [按实际增益调用、跨视角证据与可学习寿命](S6_PROTOCOL.md) · `S6_PROTOCOL.md`
- [放宽的边际价值与继续保留的选择](S6_RETENTION.md) · `S6_RETENTION.md`
- [调用增益、跨视角几何与编辑寿命复核](S6_REVIEW.md) · `S6_REVIEW.md`

## S7

- [S7-A　相机、旧门柱与缺面怎样竞争同一片误差](S7_COMPETITION.md) · `S7_COMPETITION.md`
- [S7-G　实采中分离相机修正、旧图融合和新增高斯](S7_CROSS.md) · `S7_CROSS.md`
- [S7-B　第三帧来不及交付时，损失来自哪里](S7_DELIVERY.md) · `S7_DELIVERY.md`
- [S7-D　一批替换在全像素上究竟改变了什么](S7_PHASE.md) · `S7_PHASE.md`
- [第六批复核口径](S7_PROTOCOL.md) · `S7_PROTOCOL.md`
- [S7-F　先撤回到期形状，再发布融合图](S7_PUBLISH.md) · `S7_PUBLISH.md`
- [SplatGain 第六批复核　哪些实验真正检验了 IROS 目标](S7_REVIEW.md) · `S7_REVIEW.md`
- [Bonn 的动捕依赖与四段深度反号复核](S7_SENSOR.md) · `S7_SENSOR.md`
- [S7-E　全图补洞与物体细节能否同时改善](S7_VIEWS.md) · `S7_VIEWS.md`

## S8

- [S8-E　从 RGB 采集到真正拿到渲染图](S8_ASYNC.md) · `S8_ASYNC.md`
- [S8-C 实采窗口　逆扰动监督能否改善下一视角](S8_BRIDGE.md) · `S8_BRIDGE.md`
- [S8-F　独立基线完整积分及复测](S8_EXTERNAL.md) · `S8_EXTERNAL.md`
- [S8-C　完整像素的结构监督会改变模型排名吗](S8_GRID.md) · `S8_GRID.md`
- [细边与远回波，少改哪些点才能保住早期地图](S8_GUARD.md) · `S8_GUARD.md`
- [S8-D　地图窗口内的相机修正应不应该传给后续跟踪](S8_HORIZON.md) · `S8_HORIZON.md`
- [S8-B　同一张旧图上的相机、表面与新增结构](S8_JOINT.md) · `S8_JOINT.md`
- [S8-C　可微消元层改变了哪一步](S8_LEARNED.md) · `S8_LEARNED.md`
- [第七批　联合估计和真实交付的开发核验](S8_PROTOCOL.md) · `S8_PROTOCOL.md`
- [S8 六线复核　相机、旧面与新增高斯联合更新](S8_REVIEW.md) · `S8_REVIEW.md`
- [S8-C 纠错　把下一张建图帧能验证的新增收益纳入监督](S8_STRUCT.md) · `S8_STRUCT.md`

## S9

- [S9 · 为什么要把相机、旧图、增点和给后续的修正拆开](S9_EVIDENCE.md) · `S9_EVIDENCE.md`
- [五段实采复核与短片诊断收尾](S9_REVIEW.md) · `S9_REVIEW.md`

## V3

- [实时交付、设备与资源](V3_DELIVERY.md) · `V3_DELIVERY.md`
- [外部方法实跑与口径](V3_EXTERNAL.md) · `V3_EXTERNAL.md`
- [v3 输入与深度标定](V3_INPUTS.md) · `V3_INPUTS.md`
- [v3 学习更新算子的实现与对照](V3_LEARN.md) · `V3_LEARN.md`
- [TUM 关键帧窗口与新增高斯的影响](V3_MAP.md) · `V3_MAP.md`
- [方法边界与代码来源](V3_METHODS.md) · `V3_METHODS.md`
- [SplatGain v3 第一阶段实验报告](V3_REPORT.md) · `V3_REPORT.md`
- [SplatGain v3 下一轮 Codex 启动词](V3_START.md) · `V3_START.md`
- [v3 共视跟踪、改锚与重定位实测](V3_TRACK.md) · `V3_TRACK.md`
- [首轮 TUM 长序列对照与项目纠偏](V3_VALIDATION.md) · `V3_VALIDATION.md`

## V3B

- [延迟收益、结构编辑与持久身份](V3B_LEARN.md) · `V3B_LEARN.md`
- [第二阶段 · 投影导数与历史支持](V3B_MAP.md) · `V3B_MAP.md`
- [SplatGain v3 第二阶段实验报告](V3B_REPORT.md) · `V3B_REPORT.md`
- [第二阶段闭环与复现实验](V3B_SYSTEM.md) · `V3B_SYSTEM.md`
- [第二阶段实测　因果跟踪、回环与有限历史修订](V3B_TRACK.md) · `V3B_TRACK.md`

## V3C

- [SplatGain 与 GOFusion 同机建图对照](V3C_DESK.md) · `V3C_DESK.md`
- [TUM 多序列同轨建图对照](V3C_SERIES.md) · `V3C_SERIES.md`

## V3D

- [七段 TUM 自主跟踪与建图](V3D_AUTONOMOUS.md) · `V3D_AUTONOMOUS.md`
- [七条 TUM 实测中，SplatGain 的优势和差距在哪里？](V3D_FINDINGS.md) · `V3D_FINDINGS.md`

## V3E

- [室内长走廊同轨建图](V3E_INDOOR.md) · `V3E_INDOOR.md`

## V3F

- [室内走廊三圈，独立跟踪与建图](V3F_AUTONOMOUS.md) · `V3F_AUTONOMOUS.md`

## 数据与文献

- [SplatGain 数据集检索与选用](datasets/README.md) · `README.md`
- [VisTa3D 四帧读取与配对核验](datasets/VISTA.md) · `VISTA.md`
- [indoor](datasets/indoor.csv) · `indoor.csv`
- [rendering_outdoor](datasets/rendering_outdoor.csv) · `rendering_outdoor.csv`
- [robotics](datasets/robotics.csv) · `robotics.csv`
- [synthetic_special](datasets/synthetic_special.csv) · `synthetic_special.csv`
- [references](references.csv) · `references.csv`
