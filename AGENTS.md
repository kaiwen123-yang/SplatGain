# SplatGain 协作约定

## 新对话从这里开始

- v9_shared_clip 为共享负载单录像，不可混用 v9_clip 和 v9_clock。第 35 节记录所有外部客户与调度器。

- [第 34 节](docs/V9.md)的 94.313% 是固定候选和扰动范围的充分保证。只有 .205% 的格改变不同于像素改变，不能省略第二次前向。

- 第 33 节的写入稳定性是针对实际观察到的关偏置扰动，不能等价于传感器或跨场景保证。结果看 v9_certificate 的三组回执。

- v9_clip 放在 v9_clock 之后，作用是每条录像独立冷启。单段允许整段数据，逐帧流仍待验证。

- v9_order_check --check 仅为开发数据。新房间不重算。第 31 节的噪声客厅改善和 fr1 反例一起读。v9_verify 提供集中复核。

- 网页已纳入办公室对照图，运行 v9_movie_panels --check 和 v8_report --check 复算。v9_movie_panels 不修改原影片或原始成绩。

- 办公室视频复核入口 v9_movie_panels，来自同一发布文件的按时刻解码。三维分数只有原 640 宽未压缩数据参与。

- [第 29 至 30 节](docs/V9.md)分开核对旧高斯衰减和合成方向偏差。v9_order 的替代读法与改写实际坐标须分别报告。

- 运行端改用 python -B -m experiments.v9_overview，新入口核对 v9_trim_boundary 的导入失败和 v9_trim_edges 的实际接续，旧版总台账保持原文。

- [第 28 节](docs/V9.md)保留 v9_trim 的浮点边界差异和原数。新视频 office-depth 54,678,556 字节已读回，见 V9_OFFICE_RESULTS。

- [影片及逐帧计数](docs/V9_OFFICE_RESULTS.md)用 2 cm 色标，另列 10 cm 命中。v9_movie_check 复核 232 对同视角条件。

- v9_office_movie 重画的是已冻结办公室 mass 与 GOFusion。颜色和深度的展示都还原原始图行序，数值保持原投影约定。不混用旧 TUM 影片。

- 新办公室结果已冻结，按 [正式读回](docs/V9_OFFICE_RESULTS.md)运行 v9_office_account --check。早先 v9_office_check 不带 --sealed 会依原设计拦一处相差 1 的边界，勿覆盖原表。

- 办公室主表第 26 节存在一条计数恒等式相差一。保持原登记及原始读回，核对单独的 v9_office_boundary。

- 第 25 节记载调度变更。office_score、trim 提前执行在原 tmux 的 readback 窗口，首看 advance 日志和实际回执。420 条已结束的颜色时钟缓存合并后只读。

- [离线复查](results/v8/index.html)增加同批空间、相机消元和前景干预。更新来源后运行 v8_report 和 v8_report --check。

- v9_trim 使用旧开发集 15 条件，与新办公室分开。[第 24 节](docs/V9.md)的 restore 需两份完整底图。新实验等待 v9_clock，不要重复启动。

- [第 23 节](docs/V9.md)固定开封提交 38d9ecaf4cbdb8350e1ea572763fa5e75708ee0f。v9_office_score 接在 v9_clock 之后，查 open、opening.json 和每个末端统计，勿按运行时间重复启动。

- 办公室四表已封存，对照 v9_office_check --sealed。原登记固定，下一步只让核验过提交标识的 v9_office_score 解码，没有据此调整模型。

- 第 22 节给出 v9_partition_maps 全量结论。3 与 7 px 同升，过近全降级，条件消息尚无独立优势。

- 办公室 424 份文件清单在 v9_office_seal 生成。V9_OFFICE.md 及登记的程序保持原样，结果更新到 V9.md 和单独的结果页。

- v9 12 份权重公开并逐件验算。办公室的主项与扩展组见[预登记](docs/V9_OFFICE.md)，须等全体地图和程序清单发布回读后再开封。

- v9_clock 主对照是 profile 对 GOFusion，ahead 是本轮 profile 提前准备，和第 140 节的 v8 ahead 含义不同。初始与修正后相机摘要分列。

- 第 20 节的 v9_native 是 CPU 与张量参考的相机核对。原轨迹边界和修正后摄像机分开报，新增 motion 入口是可选项。

- v9 的参数清单见 results/v9/partition_weights.csv，42,989,678 参数与 v8 旧 42,620,266 参数不可混载。

- [第 19 节](docs/V9.md)的 12 个 600 步终点全，池化仍是强对照。不能用训练损失替代第 18 节的全部地图读回。

- 按[第 18 节](docs/V9.md)查 v9_partition_maps。empty 是原 mass 主图，equal 控制实际激活数但不等运行成本。

- [v9 第 17 节](docs/V9.md)先看 v9_partition_train 回执与 state.pt。离散相机仅用于补充窄前景，训练用原 60 个窗口。

- [第 16 节](docs/V9.md)的双曝光解算在实际建图前只读前端，动捕只供事后配对。不能用第 140 节给 profile 计时。

- v9_options 分 60 个训练、6 个内部窗口和 15 个无标签开发条件。第 15 节的匹配旧点只代表补充窄层，主图仍见到全部写入。

- 同一批 12.428 倍文件的可见面看 [v9 第 14 节](docs/V9.md)，20 mm 结果有利，40 mm xyz 假面反例仍在。

- v9_peaks_check --check 核对 [第 13 节](docs/V9.md)。干净组窄结构可改善，真实与加噪 10 cm 均没过。

- [第 12 节](docs/V9.md)用原 prefetch_clock 文件重算三维空间量，分同一七对与全部八对，不能沿用色彩试验的旧 3D 统计。

- 第 11 节 peaks 只在 shared 已有地图上看深度。union 对应上一节 shared_front，不能与同时写背景的 shared 混比。

- v9_motion 用全部 418 次写入，区别于 v9_repose 的 417 次动捕对照。核对 [第 10 节](docs/V9.md)及独立回执。

- [v9 第 9 节](docs/V9.md)的 strips 实图为负结果，勿将三点支持票数当作恢复。用 v9_strips_check --check 验证。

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

- [离线中文结果页](results/v8/index.html)已含第 106 至 139 节的主要对照。python -B -m experiments.v8_report --check 只核对已冻结的脚本与输入。

- [v9 观察核查](docs/V9.md)只在冻结后评价实际三点的可见性，不可把查询条件传给模型。两组重复不等于两个独立场地。

- [办公室预登记](docs/V9_OFFICE.md)和[数据入口](experiments/v9_office_source.py)。v9_office_source 的原始 PNG 允许传输校验。查询图像的内容在另行签收前封存。

- 先读[唯一规划页首](docs/IROS_SYSTEM.md)、[科研验收原文](docs/IROS_SYSTEM.md#research-tests)和[北京时间日志](logs/2027-01-01.md)。自研 RGB-D 3DGS 的首要目标是提高交付地图质量。三项创新按原文，单板工程另列。优先准备 IROS，跨场地长期实证另记。
- [入场复核](docs/V8_REVIEW.md)包括早期提交、原始实验与发布。旧 11 物体和[六段前瞻](docs/V8_TRANSFER.md)已经开封，不再选型。新[办公室清单](docs/V9_OFFICE.md)只用写入侧验证标定，未签收全体地图和读图代码前不得解码查询，不能用它调参。
- [D57 操作](docs/V8_RUN.md)沿用当前 SG_RUN 与 experiments/v8_env.sh，新增试验存放独立的 v9 子目录，继承的父输入只读。核对 G、H、D57 与 GitHub，运行 python -B -m experiments.v8_overview。已完成的训练不重跑，非零退出与补测分别保留。原 v7 如需复核先按其独立环境设置 SG_RUN。
- [本次主证据](docs/V8.md)第 106、117、119、128、132、135、137 至 139 节分别核对地图身份、读法和时钟。初始 12.89 倍、方向版 10.44 倍、后续支撑修订版 8.88 倍不可混用。对照先检查实图、删段和反例。新版已训练不代表效果优于亲本。公开权重以[逐件索引](docs/V8_WEIGHTS.md)为准。
- 私人走廊只发布不可逆折级汇总。不同折训练与标签不能互用。保持已经转为草稿的历史发布及原 67 个附件，不自动重新公开、不对外给出恢复位置。来源、日志、原始地图、校准、优化器、权重和后续测试依赖不得误删。
- [更早各轮入口与特殊失败](docs/archive/ENTRY_TO_V8.md)只在对应历史核查时查阅。历史上的“当前”和“下一步”不表示现在的任务。
- 无需重新梳理旧路线。除非用户要求历史对照，跳过 docs/archive/、旧规划入口和历史日志中的旧行动项。历史实验只用于复核证据。
- 自研完整的 RGB-D 3DGS 建图系统。GOFusion 只作独立外部基线。目标是同一 Jetson Orin NX 上以相同或更少资源取得更好的地图质量。大型 Transformer 直接参与地图更新。未经实测不宣称新系统已完成或已超过对照。
- 新的研究决定和当前进度更新在唯一规划页，专题推导及实验另文链接。若用户明确调整方向，以新指令为准。

## 开发和提交

- 按可验证的工作单元增量提交。完成一项就把当日工作日志和相关文件一起推送到 GitHub，不等固定时间，不设置定时任务。
- 日志按北京时间存入 logs/YYYY-MM-DD.md。每项写明问题、实际改动、解决办法、测试命令、数据/配置、结果、限制和未完成事项。未运行时注明原因。当天多次工作追加到同一份记录，保留协作者既有文字。
- 提交前核对分支和远端的新提交，按文件指定暂存内容，检查 git diff --cached --check。禁止强推、覆盖协作者的修改或提交私有数据、凭据、机器绝对路径和非授权全文。
- 2026-12-26 起本轮在 D57 上执行自研建图、训练、实采重放与对照。使用 tmux 和基于结果校验的后继任务，不设后台结束时间。真实机器人和 NX 实机结果分别核准。G/H 仅同步跟踪文件，不另存本轮实验目录。AutoDL 访问 GitHub 时先核对官方学术加速入口和实际提示。若入口提示停止维护，不要宣称已启用，不配置第三方代理。可用授权的 GitHub 接口逐对象核对提交、前置分支标识和回读结果。同步服从当次磁盘维护指示。
- 第 4 节前三项是科研核验。大型 Transformer 要进入相机、旧面和新结构的联合更新。同资源比较几何与外观。重访应减少假面并保住细结构。第 4 类单板工程验收单列。旧 P0–P4 租卡计划作废，v3p 是历史版本。每一轮先核对页首、最新 GitHub 提交、实际运行回执及失败记录。
- 清理仅限本项目。上传前核对公开许可，上传后按对象或清单逐件回读，保留正在使用的来源、依赖、模型、恢复点和未公开材料。不要把私有实录、轨迹、可逆地图或包含它们的交接包推送至公开仓库。
- 2026-12-27 研究者已明确恢复 D57 科研，先读[当前计划](docs/IROS_SYSTEM.md)、[本轮审查](docs/V3AF_REVIEW.md)与[首日日志](logs/2026-12-27.md)、[跨日记录](logs/2026-12-28.md)。2026-12-26 的[审查](docs/ROUND_REVIEW.md)和[工作稿](docs/study/README.md)已封存，原暂停与旧日程只作历史记录。按当前轮次的校验结果决定任务接续，不设定时器。不得把同一会话的数值复核称为独立同行评审。
- 维护唯一规划的页首判断，阶段结束就把旧行动项收入历史折叠区。新对话先读该页及[持续学习判据](docs/V3AA.md)、[原生计时](docs/V3AB_NATIVE.md)、[加强外部对照](docs/GO_STRESS.md)、[来源相机控制](docs/V3AE_SOURCE.md)。分清 399 个已有相机与 418 个原始写入、full 重算场和 vjoint 学习场、改变读出和改变地图、工作站时钟和板端资源。
- 新阶段从[当前三项验证表](docs/IROS_SYSTEM.md)进入。特别区分[宽度可行性代理](docs/V3AJ_INTERVAL.md)、[真实三点命中](docs/V3AF_SHAPE.md)和[合成物体真值](docs/V3AL_CHANGE.md)。同一物理场地的重叠前缀、种子与相邻视点不能当作独立场景。本轮学习使用独立试验根 SG_RUN，旧输入根 BASE 保持原意。读[原生双轨](docs/V3AP_CLOCK.md)时区分解析主组 shared 与副组 compact、replace。注意进程负载与逐段反例。六段共用 449 次写入的对照见[因果恢复](docs/V3AV_ANCHORS.md)，单场地八个时间前缀见[重访选择](docs/V3BA_CAMERA.md)。已披露的数据通过[逐视角清单](docs/study/EVIDENCE_A.md)核对后增量发布。
- 本轮最新反例优先核对[相机末次回传](docs/V3BD_PREDICT.md)、[真实窄目标](docs/V3BJ_REGISTRATION.md)和[含估姿实测](docs/V3BH_PIPELINE.md)。新[相机与旧新面竞争](docs/V3BL_CONTACT.md)、[共用前端](docs/V3BK_LANDMARK.md)及[新序列](docs/V3BI_TRANSFER.md)的输入、交付与评分要分开验。不得以紧凑解析的速度、参考相机的质量或受控薄板的成功分别代替三项实际结果。进度和后继决策只更新在唯一规划页。
- [可复跑入口](docs/NATIVE_EXAMPLE.md)和[公开推理文件](https://github.com/kaiwen123-yang/SplatGain/releases/tag/iros-native-20261227)对应 8c9512c 的两个原生架构。公开包的摘要应逐字节相同，独立重建依然可能因低分差改变动作或量化值。先看[最新原生配对](docs/V3BM_SPARSE.md)、[相机精度](docs/V3BK_LANDMARK.md)、[第三圈读回](docs/V3BP_RANGE.md)以及[学习机制](docs/V3BL_CONTACT.md)。工作站单批八项均值不能替代跨场地、去一段检验、实机与持续重访。保留优化器和后续试验所需权重。
- 历史、合成、真实新实验分开报告。比较策略要冻结输入和候选，等点数不能替代等耗时。

- 2026-12-28 的复核入口是[六轮端到端](docs/V3BM_SPARSE.md)、[扫描与物体](docs/V3BX_SCANS.md)、[跨帧特征](docs/V3BY_MIXED.md)、[原生测距](docs/V3BZ_CDF.md)。双批次四段均值、六个整轮与单场景逐项通过分开。给定姿态、标定假设和可观测性判据随数据说明。对话交接不应改变 D57 任务。检查 tmux、日志、退出码与末端表是否齐备，再决定接续，避免重跑正在执行的阶段。

- [交接页](docs/HANDOFF_20261228.md)和[十页工作稿](docs/study/revision/README.md)固定当时截面。执行 `python -B -m experiments.handoff_20261228 --verify` 可只读检查。BI 与 BW 共用同六段，外部比较仅五段配对，不能套用四段 TUM 的速度。BY 的混合导数模型与原生 AU 计时版本分列。
