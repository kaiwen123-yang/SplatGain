# v8 末期到 v9 第 35 节的逐项入口

这是原记录的历史截面，供回查。等待与启动命令不代表当前安排。请先读[现行规划页首](../IROS_SYSTEM.md)。

- v9_shared_clip 为共享负载单录像，不可混用 v9_clip 和 v9_clock。第 35 节记录所有外部客户与调度器。

- [第 34 节](../../docs/V9.md)的 94.313% 是固定候选和扰动范围的充分保证。只有 .205% 的格改变不同于像素改变，不能省略第二次前向。

- 第 33 节的写入稳定性是针对实际观察到的关偏置扰动，不能等价于传感器或跨场景保证。结果看 v9_certificate 的三组回执。

- v9_clip 放在 v9_clock 之后，作用是每条录像独立冷启。单段允许整段数据，逐帧流仍待验证。

- v9_order_check --check 仅为开发数据。新房间不重算。第 31 节的噪声客厅改善和 fr1 反例一起读。v9_verify 提供集中复核。

- 网页已纳入办公室对照图，运行 v9_movie_panels --check 和 v8_report --check 复算。v9_movie_panels 不修改原影片或原始成绩。

- 办公室视频复核入口 v9_movie_panels，来自同一发布文件的按时刻解码。三维分数只有原 640 宽未压缩数据参与。

- [第 29 至 30 节](../../docs/V9.md)分开核对旧高斯衰减和合成方向偏差。v9_order 的替代读法与改写实际坐标须分别报告。

- 运行端改用 python -B -m experiments.v9_overview，新入口核对 v9_trim_boundary 的导入失败和 v9_trim_edges 的实际接续，旧版总台账保持原文。

- [第 28 节](../../docs/V9.md)保留 v9_trim 的浮点边界差异和原数。新视频 office-depth 54,678,556 字节已读回，见 V9_OFFICE_RESULTS。

- [影片及逐帧计数](../../docs/V9_OFFICE_RESULTS.md)用 2 cm 色标，另列 10 cm 命中。v9_movie_check 复核 232 对同视角条件。

- v9_office_movie 重画的是已冻结办公室 mass 与 GOFusion。颜色和深度的展示都还原原始图行序，数值保持原投影约定。不混用旧 TUM 影片。

- 新办公室结果已冻结，按 [正式读回](../../docs/V9_OFFICE_RESULTS.md)运行 v9_office_account --check。早先 v9_office_check 不带 --sealed 会依原设计拦一处相差 1 的边界，勿覆盖原表。

- 办公室主表第 26 节存在一条计数恒等式相差一。保持原登记及原始读回，核对单独的 v9_office_boundary。

- 第 25 节记载调度变更。office_score、trim 提前执行在原 tmux 的 readback 窗口，首看 advance 日志和实际回执。420 条已结束的颜色时钟缓存合并后只读。

- [离线复查](../../results/v8/index.html)增加同批空间、相机消元和前景干预。更新来源后运行 v8_report 和 v8_report --check。

- v9_trim 使用旧开发集 15 条件，与新办公室分开。[第 24 节](../../docs/V9.md)的 restore 需两份完整底图。新实验等待 v9_clock，不要重复启动。

- [第 23 节](../../docs/V9.md)固定开封提交 38d9ecaf4cbdb8350e1ea572763fa5e75708ee0f。v9_office_score 接在 v9_clock 之后，查 open、opening.json 和每个末端统计，勿按运行时间重复启动。

- 办公室四表已封存，对照 v9_office_check --sealed。原登记固定，下一步只让核验过提交标识的 v9_office_score 解码，没有据此调整模型。

- 第 22 节给出 v9_partition_maps 全量结论。3 与 7 px 同升，过近全降级，条件消息尚无独立优势。

- 办公室 424 份文件清单在 v9_office_seal 生成。V9_OFFICE.md 及登记的程序保持原样，结果更新到 V9.md 和单独的结果页。

- v9 12 份权重公开并逐件验算。办公室的主项与扩展组见[预登记](../../docs/V9_OFFICE.md)，须等全体地图和程序清单发布回读后再开封。

- v9_clock 主对照是 profile 对 GOFusion，ahead 是本轮 profile 提前准备，和第 140 节的 v8 ahead 含义不同。初始与修正后相机摘要分列。

- 第 20 节的 v9_native 是 CPU 与张量参考的相机核对。原轨迹边界和修正后摄像机分开报，新增 motion 入口是可选项。

- v9 的参数清单见 results/v9/partition_weights.csv，42,989,678 参数与 v8 旧 42,620,266 参数不可混载。

- [第 19 节](../../docs/V9.md)的 12 个 600 步终点全，池化仍是强对照。不能用训练损失替代第 18 节的全部地图读回。

- 按[第 18 节](../../docs/V9.md)查 v9_partition_maps。empty 是原 mass 主图，equal 控制实际激活数但不等运行成本。

- [v9 第 17 节](../../docs/V9.md)先看 v9_partition_train 回执与 state.pt。离散相机仅用于补充窄前景，训练用原 60 个窗口。

- [第 16 节](../../docs/V9.md)的双曝光解算在实际建图前只读前端，动捕只供事后配对。不能用第 140 节给 profile 计时。

- v9_options 分 60 个训练、6 个内部窗口和 15 个无标签开发条件。第 15 节的匹配旧点只代表补充窄层，主图仍见到全部写入。

- 同一批 12.428 倍文件的可见面看 [v9 第 14 节](../../docs/V9.md)，20 mm 结果有利，40 mm xyz 假面反例仍在。

- v9_peaks_check --check 核对 [第 13 节](../../docs/V9.md)。干净组窄结构可改善，真实与加噪 10 cm 均没过。

- [第 12 节](../../docs/V9.md)用原 prefetch_clock 文件重算三维空间量，分同一七对与全部八对，不能沿用色彩试验的旧 3D 统计。

- 第 11 节 peaks 只在 shared 已有地图上看深度。union 对应上一节 shared_front，不能与同时写背景的 shared 混比。

- v9_motion 用全部 418 次写入，区别于 v9_repose 的 417 次动捕对照。核对 [第 10 节](../../docs/V9.md)及独立回执。

- [v9 第 9 节](../../docs/V9.md)的 strips 实图为负结果，勿将三点支持票数当作恢复。用 v9_strips_check --check 验证。

- 第 8 节重建控制的两种动捕时间只作诊断。desk2 少了第 4 个写入，原 418 与本次 417 不能并表。

- v9 第 7 节新增几何是附加文件，不属于原成本；旧图不能覆盖。先核验 v9_strips 的损伤和三点，再决定是否值得保留。

- v9_office_build 仅签收 96 份自研基准及 16 个外部交付。未评分时不可据签收数推断优劣。

- v9 第 5 至 6 节区分共同 417 写入的姿态诊断与 418 次原始部署。v9_repose 外部失败要保留，登记时刻不是实时运行计时。

- V8_COLOR 的 prefetch_replay 已用公开 NPZ 完成 418 次写入、四个独立进程首帧检查和 81 个时刻的实际重读。

- 第 140 节 prefetch_clock 的 12.428 倍指四段独立输入的工作站批处理，峰值显存 1,114 MiB 高于 GOFusion。另查 prefetch_replay 的公开权重复跑。

- v9_office_build 只构造未评分的基准图。所有图片、位姿、模型和提交校验后仍须独立的首次开封步骤。

- 新办公室 574 次写入、116 个独立查询时刻已按原始编号检查，v9_office_input 通过不代表已经开封。

- v9_office_input 的 calibration 仅核对写入相机，不能拿来当作留出读图。正式评价仍按 V9_OFFICE 的冻结条件。

- v9 第 4 节整数偏移是事后归因。先确认 v9_shifts 的三项数值校验和零偏对回，不得将 GT 数据传入实际写图。

- v9 第 3 节的见证数按中心合计，与 v8 第 128 节逐段等权严格分开。当前对照只用于解释冻结地图，不得输入网络。

- [离线中文结果页](../../results/v8/index.html)已含第 106 至 139 节的主要对照。python -B -m experiments.v8_report --check 只核对已冻结的脚本与输入。

- [v9 观察核查](../../docs/V9.md)只在冻结后评价实际三点的可见性，不可把查询条件传给模型。两组重复不等于两个独立场地。

- [办公室预登记](../../docs/V9_OFFICE.md)和[数据入口](../../experiments/v9_office_source.py)。v9_office_source 的原始 PNG 允许传输校验。查询图像的内容在另行签收前封存。

- 先读[唯一规划页首](../../docs/IROS_SYSTEM.md)、[科研验收原文](../../docs/IROS_SYSTEM.md#research-tests)和[北京时间日志](../../logs/2027-01-01.md)。自研 RGB-D 3DGS 的首要目标是提高交付地图质量。三项创新按原文，单板工程另列。优先准备 IROS，跨场地长期实证另记。
- [入场复核](../../docs/V8_REVIEW.md)包括早期提交、原始实验与发布。旧 11 物体和[六段前瞻](../../docs/V8_TRANSFER.md)已经开封，不再选型。新[办公室清单](../../docs/V9_OFFICE.md)只用写入侧验证标定，未签收全体地图和读图代码前不得解码查询，不能用它调参。
- [D57 操作](../../docs/V8_RUN.md)沿用当前 SG_RUN 与 experiments/v8_env.sh，新增试验存放独立的 v9 子目录，继承的父输入只读。核对 G、H、D57 与 GitHub，运行 python -B -m experiments.v8_overview。已完成的训练不重跑，非零退出与补测分别保留。原 v7 如需复核先按其独立环境设置 SG_RUN。
- [本次主证据](../../docs/V8.md)第 106、117、119、128、132、135、137 至 139 节分别核对地图身份、读法和时钟。初始 12.89 倍、方向版 10.44 倍、后续支撑修订版 8.88 倍不可混用。对照先检查实图、删段和反例。新版已训练不代表效果优于亲本。公开权重以[逐件索引](../../docs/V8_WEIGHTS.md)为准。
