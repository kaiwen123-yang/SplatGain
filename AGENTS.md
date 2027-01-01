# SplatGain 协作约定

## 新对话从这里开始

- 新增的 [12 份 TUM 推理权重](docs/V8_WEIGHTS.md)与 v9 不能混用。验证公开元数据用 v10_release_check --github。

- Reach 检查是事后逐像素界。Rear 直接改新层不透明度，与叠加和查询选图严格分开。详见[第 15 至 16 节](docs/V10.md)。

- Guard 已签收。检查 python -B -m experiments.v10_guard_check --check。另以 Reach 做事后逐像素上界检验，不能当作模型成绩。

- 追加 Guard 独立于原自动链。按 status/Guard.json 与 Guard/seal.json 核实，只用写入删点，不能用写入端零冲突表述为评价结论。

- v10 的 A–D、P、Gate、三种子和 465 份叠加、1,920 行读回已验收。见[实图结果](docs/V10.md)、[离线复查](results/v10/index.html)。不得重新运行已签收任务。

- E11/29/47 及 Maps 已签收。附加 Pose 和 CD 见[第 9 节](docs/V10.md)，v10_verify --live --full 执行 D57 逐件核对。Read 须看最终 status/Read.json。

- 四路和 Gate 均通过运行验收，E 三种子已实际开始。另查 v10_jan01_Pose 与 v10_jan01_CD 两个独立实验。以有签收的结果为准。

- 实时进度优先用 python -B -m experiments.v10_audit --live，逐条重验加 --full。B、C、D 与三批 P 已核实。第 6 节的 711 与错位 649 同读。

- v10 的 follow 负责 Gate、E11/E29/E47、Maps、Read。检查 status、各自签收和是否有 skip.json。P 组为训练机会检查，52/60 是拟合后验机会，不能作为网络成绩。

- v10 的 P0、P1、P2 指三个原 TUM 训练录像的拟合窗口，与废止的租卡阶段无关。详见[第 4 节](docs/V10.md)。

- 新批次从 [v10](docs/V10.md) 开始，SG_BATCH=v10_jan01。先查 v10_queue status，原 v9_overview 不含新批次。

- [本轮回执](results/v9/final_receipts.csv)和[接续说明](docs/V8_RUN.md)是 v8/v9 历史状态。132 项均已查明。先查实时状态，不重复启动。

- [工作稿与 38 页附录](docs/study/v8/README.md)的源提交是 a36d21e8，证据版本 434d9033。第 42 节为之后补充的整图选择界限。新工作从[当前任务](docs/IROS_SYSTEM.md)开始，保留原三项和独立工程验收。
- [第 38 至 42 节](docs/V9.md)区分批处理、单条启动、等待与跨录像预读。去段比较用 complete 确保同轮所有程序未见设备并用。PSNR 跨平台精确复算见[说明](docs/V8_RUN.md)。
- 先读[唯一规划页首](docs/IROS_SYSTEM.md)、[三项验收原文](docs/IROS_SYSTEM.md#research-tests)、[科学审查](docs/V9_REVIEW.md)和[北京时间日志](logs/2027-01-01.md)。建图质量优先，单板工程独立验收。
- [新房间](docs/V9_OFFICE_RESULTS.md)、原 11 个物体和前瞻六段均已评分，不再用于选模型。不要更改冻结清单中的原程序。用 v9_office_account --check 复核一处浮点边界。原 v9_office_check 只用 --sealed。
- 在 D57 的 v8 检出根执行 source experiments/v8_env.sh，再运行 python -B -m experiments.v9_overview。先查[任务说明](docs/V8_RUN.md)。本轮各组成功子回执、失败及接续都保留，不要重复启动。
- [实际计时](docs/V8.md)第 140 节和 [v9 第 14 节](docs/V9.md)使用同一批地图。不同读法、容量、工作量及相机来源分开报告。v9_clock、v9_clip、v9_shared_clip 不可混算。
- 已公开统计可用 python -B -m experiments.v9_verify 检查。交互页运行 v8_report 后加 --check。权重按[公开索引](docs/V8_WEIGHTS.md)验收。[逐轮旧行](docs/archive/ENTRY_TO_V9_35.md)只用于追溯，已有时钟缓存按只读处理。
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
