# 从第一次提交到 v3u 的证据核对

2026-12-26 北京时间。研究决定只看[现行规划](IROS_SYSTEM.md)。此页记载历史口径，后续实验另记。

## 阅读和复核边界

[首个提交](https://github.com/kaiwen123-yang/SplatGain/commit/5c364e8f7d959d2c6413ea5d6be9c1ef4f46533c) 至 [交接快照](https://github.com/kaiwen123-yang/SplatGain/commit/c66153fb7178d11b05a15a5bf0beb222c56414c9) 主线共 660 提交。含另三条分支独有提交后，8 个远端分支、3 个标签可达 663 提交、3,981 个树和 4,702 个文件对象。对 736,182,199 字节逐对象读取并重算标识。快照 3,359 个文件共 660,649,976 字节。1,135 份 Python 源码做语法树解析，911 个测试函数定义和测试实跑次数分开。1,401 份 CSV 按表头后记录计 990,064 行。十版 MP4 完整解码，重点画面与数字另核。逐字节校验能发现数据损坏，不保证逐行逻辑正确。复核入口为 [逐文件目录](../results/v3v/inventory.csv)、[对象计数](../results/v3v/objects.csv) 和 [复算脚本](../experiments/v3v_inventory.py)。

三个公开附件均从 GitHub 读取原字节，比对外层 SHA-256、解压 CRC 与包内 SHA256SUMS，按各自表头检查行宽。公开归档与含有实采数据的受控交接包用途不同。

| 发布记录 | 实际内容 | 使用限制 |
|---|---|---|
| [D57 训练曲线](https://github.com/kaiwen123-yang/SplatGain/releases/tag/d57-history-20261221) | 8,434,464 字节，201 份曲线，155,520 行，11 种表头 | v3h–v3p 版本损失不同。[分支日志](https://github.com/kaiwen123-yang/SplatGain/blob/04ba2e7/logs/2026-12-21.md) |
| [D57 逐视点](https://github.com/kaiwen123-yang/SplatGain/releases/tag/d57-archive-20261224) | 19,901,968 字节，3,002 份唯一逐视点表和 1 份索引，3,654 个逻辑路径 | 归档记录 522 个有缺失的条件，不能把去重后行数当作原始样本量。[分支日志与恢复说明](https://github.com/kaiwen123-yang/SplatGain/blob/53cf4e2/logs/2026-12-24.md) |
| [D54 数值归档](https://github.com/kaiwen123-yang/SplatGain/releases/tag/d54-archive-20261224) | 7,865,175 字节，806 份表，306,517 行，23 种表头 | 11,118 行包含空值或非有限值字段，可能含不适用项，未按零填补。[明细](../logs/2026-12-24.md) |

## 版本沿革与影响

- [早期总计划](archive/PLAN.md) 与 [IROS 旧计划](archive/IROS_PLAN.md) 保存当时的问题。B0 检验配对射线风险、流和位姿校正。B1–B3 把增益与损坏分开，真实短窗存在符号反转。[早期索引](V3G_INDEX.md)里的“无 release”只对应当时快照。
- [S0](S0_EXTERNAL.md) 到 [S9](S9_REVIEW.md) 逐步实现从空图构图、跟踪、计量、筛选、撤回和反馈。S8 的单次后续收益与持续写入末态方向相反。历史 S 编号与现行里程碑名称不一一对应。
- [v3](V3_REPORT.md) 到 [v3f](V3F_AUTONOMOUS.md) 拆开真实输入、共同相机、自主跟踪、读出方法和失跟。输入或深度定义变化会改变胜负。v3g–v3k 的定位和来源实验把长间隔重访与同圈插值分开。v3l–v3r 引入物理表面配对、条件求解与可见性切换。逐项内容、反例与原表见[分期复核](V3S_EVIDENCE.md)。
- [v3s](V3S.md) 有边缘收益，[v3t](V3T.md) 学习选择性介入，[v3u](V3U.md) 增加局部组合、持续后续策略、影响关系和撤销。v3u 目标只有两项改善，主模型对 DDD 和同参 MLP 在 fr1 的均值分别低 0.01095、0.01719 个百分点。种子间 170、4、0 次介入，不能把完全回退算作学习获益。延迟标签时序错误在正式拟合前纠正。[时钟复核](../results/v3u/clock_check.csv)和[同损失重排](../results/v3u/repeat_paired.csv)均需保留。
- 最后一次交接包含可重放的实采材料。[交接边界](V3U_HANDOFF.md)列明重放范围。受控存储后续收起了部分早期地图，先读恢复索引。历史归档、交接和新实验分别记账。

## 视频对数字的约束

[旧影片](../results/v3u/comparison.mp4)和[同帧表](../results/v3u/film_focus.csv)的第 11 号种子在约 84 秒处，desk2 第 279 帧对 v3t 多 749 个正确像素，边缘只占 4 个，笔记本轮廓仍难辨。89 秒的 fr2/desk 第 1439 帧多个自研方案都在 3% 左右，GOFusion 也只有 6.49%。94 秒的 room 第 199 帧窗上方有重复条带，原图与各重建相差明显。99 秒与 104 秒分别是净增 1,030 和净减 1,422 的事后极值。走廊只显示分块正确率，不能凭色块推断门宽或小物体保真。四段 fr1 平均的正差不能抵销 fr2/desk 和 fr3 长办公室落后外部基线的事实。

## 本轮新增的第四份 Release

[2026-12-26 · D57 v3v–v3y 数值增量](https://github.com/kaiwen123-yang/SplatGain/releases/tag/d57-evidence-20261226) 绑定 90c20f8。公开 TUM 部分涵盖 895 个逻辑条件、32,556 行。排除与上一份归档重复的 7 个路径，85 个批内复用，新收录 803 份唯一表、30,428 行。总长度 4,794,582 字节，SHA-256 为 a8f86437fc9d576efd5bc42d4740826711b52a37f4228df7cf309ed8a1ad79ec。索引给出每个路径、内容散列、行数和引用位置。仅含[通过固定列及数值校验](../experiments/v3y_archive.py)的逐视点计数和质量。下载成包重新检查了字节、CRC、内部完整性及历史引用。附加的 v3z 人工干预另列于版本控制，不与原场景结果合并。

## 本轮收口的第五份 Release

[2026-12-26 · 工作稿及公开逐视角复核](https://github.com/kaiwen123-yang/SplatGain/releases/tag/iros-review-20261226) 固定到 [fe27838](https://github.com/kaiwen123-yang/SplatGain/tree/fe27838ffe76b51ad3c5e3c57a978ba697acd8d1)。科学数据的截止提交为 [aa9ad79](https://github.com/kaiwen123-yang/SplatGain/tree/aa9ad79d00dac6d7644cfbf79991e709913e15b2)。发布后又单独复核了所有下载附件。下列 SHA-256 对应公布的原字节。

| 文件 | 字节 | SHA-256 |
|---|---:|---|
| [技术稿 PDF](https://github.com/kaiwen123-yang/SplatGain/releases/download/iros-review-20261226/SplatGain-IROS-study-20261226.pdf) |1,094,645| `efd873ba1d58edc058cb64f1ac9dde2755f726aa3420394b6befecfc25fb247a` |
| [v3z 至 v3ae 数值增量](https://github.com/kaiwen123-yang/SplatGain/releases/download/iros-review-20261226/SplatGain-v3z-v3ae-numerical-views.zip) |6,673,166| `f0e1f7718c547a0494b485439c0d397d1ea1755b4d727191cc90230a209f0196` |

[归档脚本](../experiments/round_evidence.py)按公开场景白名单、视角时钟、固定字段和整数分区审查输入。索引包含 1,460 个逻辑路径，49,901 行。TUM 为 1,124 条路径，ETH3D 为 336 条。引用此前内容 16 次，批内复用 160 次，新增 1,284 份唯一数值表、46,392 行。索引将每个逻辑路径指向真实内容。没有额外上传私人录像、原始数据、地图或训练权重。

发布前后都用实际下载验证两个文件。另在便携工作区仅用公开代码与三份先后发布的 D57 逐视角 ZIP 完成全索引复算。排除仅在 D57 使用的中间制品与文件字节检查字段后，两份输出一致。见[复算方法](study/README.md)、[审查](ROUND_REVIEW.md)与[机器输出](../results/review/recomputed.json)。
