# SplatGain 协作约定

## 新对话从这里开始

- 第 139 节 address 与 address_sizes 完成，旧图权重覆盖不是动作收益。量化范围解释不了两种网络主要差别。

- 第 138 节 prefetch_clock 与第 137 节 context_clock 独立计时。新路径只多准备一段，不能把子时钟直接相加。

- 第 137 节新整体进程主项 8.882 倍。address 的六个非 640 尺寸的辅助标记失败仅由 address_sizes 补读。

- V8_WEIGHTS 列出 96 个推理文件。第 135 节的 27 个续训权重另用 v8_contrast_receipts --github 检查，不能替换部署中的 odds 11。

- 第 136 节 address 在整段计时完成后接续。固定边界只写被选点，grid 只量化原图，接触权重按未改底图统计。

- 第 135 节训练与实图均完成。signed 对比同种子 parent、普通注意力、外置解和池化保留负结果，不替换既有主版本。

- 第 134 节 context_clock 必须检查每轮全部六项。原 vector、仅有颜色表、改几何后重估和外部不能拆开拼接。

- 第 133 节 27 份 contrast_fit 和对应参数清单已经验收，真实地图以 contrast_maps 为准。

- 物理支撑实验第 132 节已收齐。新 27 份参数使用 v8_contrast_weights，原 v8_public_weights 明细 69 份不变。

- 第 131 节 contrast_maps 自动接续。有 49 份每段，不含另读的 compact。support_read 保留旧 88 行，新几何必须读 support_field_read。

- 第 130 节 contrast_fit 为新的 27 组实际续训，必须与原模型、同权重干预和最终建图分别核对。未使用留出或前瞻标签。

- 第 129 节 support_field 改写物理三轴高斯。不能拿未截顶的二维积分当作透射率保证。待查原文件、对照与两种完整读图。

- 第 128 节有明确的两层选择上限。客厅全宽 3 px 上界低于外部实图，不可用事后选择作为方法。

- 第 127 节补算只改十颗记录，不能消除第 126 节原始数值反例。

- 第 126 节的全宽 desk2 两次外部失败，且自研一个解残差超限。原组不变，grid_balance 另列同起点修正。

- 第 125 节 layers 的 possible 为使用查询真值的逐中心放松上界。与原层、补充层和其他真实读图规则严格分列。

- 第 124 节 real_grid 用 v7/resolution 冻结的真实 418 次观测，不重复外部实验。两个全宽 desk2 失败须和三段共同分母分别报告。

- 第 123 节 31 张图的未测距颜色实验已经完成。均色与 fit 的差值远小于恢复背景本身的改善。

- 第 122 节只用未测距的写入颜色。unranged 的五份表、相反方向和未处理对照均保留。检验 geometry 和有效区域，禁止推断无测距的位置可通行。

- 第 121 节分清双层无覆盖与有测深的漏面。全幅颜色、有效测深和空间表面必须都保留。

- 第 120 节 read_pixels 在 648 次观察中定位了 77 个单通道末位差。不要覆盖任何原始测量。

- 历史 Release 入场清单 571 件已经逐件对回，见 V8_REVIEW 末节。保留此前转草稿的发布和所有原附件，禁止自动重新公开。

- 第 119 节只计预制图的加载、逐帧返回主存和复读。read_resume 的 7 个子任务均完成。单张与批量读图的色差看 read_pixels。

- 第 118 节 composite 分解 31 份已交付文件中的颜色误差，不读前瞻六段，不改变几何。

- read_cost 的空标准输出导致文件验收失败。仅 read_resume 的 records、五路重绘与 join 全部通过才算完成。不要重跑读图计时。

- 第 117 节 color_surface 对应第 106 节的 vector 和 GOFusion，不能借用早期 odds 的三维数值。

- [第 116 节](docs/V8.md) grid 与外部在相同的 160、320、640 输入上检查。相同 640 分段射线下粗几何很接近，薄结构和颜色明显落后，不能借用工作站时钟。

- [第 115 节](docs/V8.md) read_cost 单列地图到 CPU 的逐次重绘，先验证首轮与缓存轮，再对回原批量评价，不与建图耗时混算。

- [第 114 节](docs/V8.md) color_surface 使用本次 vector 和 GOFusion 文件。第 94 节仅对应旧版，两个时钟下的空间表不能复用。

- 历史恢复材料中有经授权收回公开访问的草稿。保持草稿与全部附件，未获重新授权不得公开、复制到公开发布或删除。无需在公开说明列出有关地址。

- [第 113 节](docs/V8.md) 16 个更大外部输入均通过。32 条件原期望差 43.558 点，在共同分段读回时为 8.809 点。检查直接中心与长轴时带上实际点数。

- [第 112 节](docs/V8.md)偏置原样与过去 75 份文件逐点相符。零矩阵和无矩阵是两个不同数值控制，不能再以变化点多作为独立作用证据。

- [第 111 节](docs/V8.md) grid 对外部相同的 160、320、640 宽写入，先查全部 48 个条件与额外读图。不同格距不是相同点数条件。

- [方向颜色复跑](docs/V8_COLOR.md)由同一份公开 NPZ 重建。独立首帧和 14 个视角都已验证。v8_color_public_check 可不访问图像复核公开汇总。

- [第 109 节](docs/V8.md) color_public 通过已发布的保护后权重重建三种方向文件，v8_read 同时支持原格式。分开看写入自检、14 个评价视角和整批时钟。

- [第 108 节](docs/V8.md) balance 50 个超限图均补算成功。走廊 33 张仅净增 69 个命中，和前次构图波动分开。该路径没有进入原计时。

- [第 107 节](docs/V8.md) attention 核对实际 Q、K、V、零矩阵与无矩阵的区别。放大和错位仅作诊断。先核对原样地图和每一笔读回。

- [第 106 节](docs/V8.md)为八轮全进程颜色对照。主组 vector 10.441 倍但显存高 6 MiB，luma 10.799 倍为对照。每版八项同时满足 8/32。

- 合成压力首次入口导入失败，原依赖未开始计算。[运行说明](docs/V8_RUN.md)明确使用 icl_strong2 与 icl_geometry2。请先查这两个组的终点。

- [三维模型复查](docs/V8_ICL.md) icl_geometry 按文件查中心、主轴和参考面。在强基线后执行，不把面距离、格网完整和原始投影命中混成一项。

- [第 105 节](docs/V8.md) balance 按写入残差复查 50 图。重建与登记、补算与重建两种差异分列。与旧版 v7_balance 不是同一组。

- [合成压力对照](docs/V8_ICL.md) icl_strong 在 color_clock 后启动。原 32 个条件的九种读法与另外 16 组更高外部分辨率输入必须分开。

- [合成首评](docs/V8_ICL.md)已完成，v8_icl_check --check 验证 32 个输入、2,432 份图及 2,496 条读取。关掉 B 的读法不是新图，四条路径为同一客厅。

- [第 103 节](docs/V8.md) reflow 已完成 920 图，联合改相机对七段只有 +.0215 点，走廊严重退步。相同末端神经编辑和相机供体分开算。

- [合成清单](docs/V8_ICL.md)的 icl_record 在 D57 锁定 2,432 个实际文件，再启动评价。v8_icl_index_check 核对 19 个程序和 16 个权重。17 个数值超限另查。

- [第 102 节](docs/V8.md) color_clock 是五程序、八轮独立实测，需等 reflow 和 icl_read。看逐进程干扰、实际写入与再读图。v8_overview 已支持这 160 张图。

- [第 101 节](docs/V8.md) direction_check 按 6 段×3 批量×3 通道核验新原生实现。预检只是分项，版本结果和第 100 节分开。

- [两部影片](results/v8/VIDEO.md)的来源和时刻不同。tour 逐帧连续渲染展示验证组 1，film 逐实测位置展示 deployment 0。v8_tour_check 和 v8_film_check 分开使用。

- [第 100 节](docs/V8.md) radiance 在公开 22 段的 PSNR 和 SSIM 都改善，LPIPS 一个反例。只改光学量，速度必须查独立完整进程。

- [连续重绘](docs/V8.md)第 99 节使用 validation 编号 1 的地图和共同估计路径，插值只作展示。它和 deployment 0 的逐观测影片分别验收。

- [第 98 节](docs/V8.md) radiance 固定几何，方向颜色多 0、3 或 9 字节每点。写入的连续颜色上界不覆盖实际 8 位新视角。单独审计额外工作量。

- [离线复查](results/v8/index.html)可切换六段相机、两种表面格宽与交互分摊。更新后运行 v8_report --check。图例中的 11 号、三种子和不同计时版本各自核算。

- [传输验收](docs/V8_ICL.md)已保留复跑使用的 2,781 个实际文件。旧归档仅为下载临时文件，不要因此重开 icl_source 或重新归档。

- [合成输入及评价](docs/V8_ICL.md) icl_record 严格等待 icl_go 和 icl_dense，icl_read 再次对表。四条轨迹为同一室内模型。仅看实际收据，避免重复启动。

- [合成制图](docs/V8_ICL.md) icl_fields 和 icl_dense 对应物理归属图和完整原生图两类，外部单独准入。防止把完整重建的位姿输入当成稀疏归属图自身的几何收益。

- [已知姿态合成数据](docs/V8_ICL.md) icl_data 对每组输入独立签收，icl_go 与自研后继分别依赖它。GOFusion 的 valid、实际文件与原相机均需核对。

- [ICL 坐标核对](docs/V8_ICL.md)只用写入帧，OBJ X 轴与图像纵轴是两项不同变换。先核对 icl_source、icl_calibration 和轨迹编号。

- [第 97 节](docs/V8.md) factor 已读回。相机约束有效，普通注意力与外置解仍有优势，11 号只测深是单种子。v8_factor_check --check 可离线核验。

- [ICL-NUIM](docs/V8_ICL.md)为一个合成客厅的四条轨迹。先核对 icl_source，原编号、负纵焦距和世界坐标要用写入端验证。不要作为新的四个真实场地。

- [论文来源](docs/study/v8/SOURCES.md)对照已有的联合求解、历史投影和相机不确定性研究，框定仍待验证的增量。旧流程不改变当前三项主张。

- [第 95 节](docs/V8.md) reflow 以 factor 的实际轨迹重新构图。相机来源和末端 odds 11 分开读，前后处理有额外成本。先看现场回执。

- [权重索引](docs/V8_WEIGHTS.md)列出三个已发布标签的 69 份权重。v8_public_receipts --github 只查最新元数据，无需批量下载。

- [第 94 节](docs/V8.md) surface 47 个任务已结束。v8_surface_check --check 核对两种空间尺度与两种读法。5 cm F1 提高和重复过近增加可以并存。

- [第 93 节](docs/V8.md)的 factor 把额外方程并入同一相机。第 91 节额外网格与本组同源格不同。先查 make、read 和回执，不重启旧组。

- [第 92 节](docs/V8.md) surface 在已知相机和已封存图上查空间表面，20 与 40 mm 网格不同，band_ray 和原始期望深度各自比较。先查回执。

- [第 91 节](docs/V8.md) admission 与 v8_admit_check 只用开发输入。错位步长保持计数，人工干预与运动捕捉分开。走廊和正文计时不能套用。

- [第 90 节](docs/V8.md)为相机和表面交换，v8_exchange_check --check 核实 900 张新图和 400 次对照读回。坐标、朝向与光学更新含义不同。走廊三折相机项均负。

- 第 89 节 admission 增读原生 3、7、11 等位置。和原来的 1、5、9 样点不重合，但来自同一传感器。不得套用第 78 节的输入与速度。

- 第 88 节包含原样和干预的实图读回。joint 的真实归属有效，但单次求解与 unpaired 在若干指标更强，原样相机局部误差增加。只作开发归因。

- 第 87 节 joint_truth 的七条原开发轨迹上，joint 相对较早 A 的误差都增加，不能用干预恢复取代运动捕捉评估。exchange 使用两个真实终点的相机与表面分离归因。

- 第 86 节 joint_truth 用原开发七段的 A 组锚定 B 组，检查实际记录的轨迹。与新六段 transfer_pose 和受控偏差响应不是同一指标。

- 论文主图用 results/v8/figures/matched_surface.png 和 matched_chair.png，实际口径为 deployment 第 0 轮。v8_film_check 分别对回统计和图像。

- 新论文 plate 用第 67 节部署第 0 轮的 desk2 第 15 与 4 个查询。旧 gain、loss 为此前第 21 节的高分辨率版，不是同一组。

- [统一权重索引](docs/V8_WEIGHTS.md)按阶段、名称、种子定位。69 份参数，四组可进入发布清单，两份已有预发布。第 85 节仅记录参数核验，不表示真实地图或独立场地数。

- 第 84 节复查三个 storage 表与只读依赖。public_weights 对照只含 TUM，排除物体与私有数据。已有两个权重预发布不能重复归档。

- 第 83 节 joint_motion 的相机响应不是绝对误差，只有 omit_owner 特意让点留在旧位置。不要把新前瞻录制与本次 25 个开发输入混成同一组。

- 第 82 节 joint_pose 的 joint 使用当前传感器测量归属的三次交替解。与第 60 节 joint 不同。21 份权重和优化器、真实改图、控制扰动、自然输入的结论应分开。

- [第 81 节](docs/V8.md)的 birth_data 源于原来 91 个输入，排除新六段。每个有约束的写入相机一组，新高斯按所属相机运动。新六段 transfer_pose 有参考轨迹，不能当作部署。

- transfer_pose 只属新六段事后冻结地图诊断，rigid 和 previous 都依赖运动捕捉参考；原开封仍是 ec82544f 的 first。

- [六段首次开封结果](docs/V8_TRANSFER.md)按 ec82544f 核对。Pioneer 的完整写入不代表轨迹精度。原期望与两边换读法、6 段和 4 段完整输入、普通网络和同起点池化各自报告。新六段不用于选择模型或调参。

- 第 80 节 rangefit 已完整核验。38.503% 是已拟合的 2,304 步文件再用 2,304 步，X1 固定；38.994% 增加读图相机校正。私有三折一处场地，原实图和末态保留。

- 六段的 234 张实际图与 36 份权重摘要在 [V8_TRANSFER](docs/V8_TRANSFER.md) 登记，必须核对本次清单提交及 opened.json 后才承认分数。保留弱纹理与 floor 的缺失和两组超限。

- 第 79 节的区间限制在写入侧与独立相机的表现不同。22 段均值与总命中方向相反。31 个输入包含重复地图与折，保留 8 个原位损伤。

- 六段原始共 779/860 次写入，floor 与弱纹理近景为不完整。transfer_maps 和 transfer_score 必须分开，programs 只登记入口，不能用未绑定完整清单的提交号开封。

- [第 78 节](docs/V8.md)是新八对补测。无 GPU 重叠 5 对，时间中位数之比 12.892，逐对比值中位数 12.358，逐段八项同过 5/20。部署首四轮、附加八轮和影片切勿合并。

- 六段新录制以 source_resume、transfer_input、transfer_maps 为当前入口。prospective_data 有三条线路切换中断，prospective_input 和 prospective_maps 是旧上游阻断，不重复启动。见[恢复说明](docs/V8_RUN.md)。

- [第 77 节](docs/V8.md)的 rangefit 从已优化终图重新初始化，是额外开销，不能用原始工作站时钟。X1、previous 分开复算。同圈以外不做轨迹平滑。

- 新版[实图视频](results/v8/VIDEO.md)只使用部署第 0 轮，原始期望和两边共同改变的分段读出分列。不要套用早期 all 画面或所有轮次的平均。

- [六段登记](docs/V8_TRANSFER.md)的 prospective_input 和 prospective_maps 只做登记和制图。实际查询评分必须持有新的完整清单提交并现场重验，不能凭源文件已取得就执行。

- 第 76 节 opacity 的 bounded 与 permuted 改变量逐编码相同。原位写入与实际重读分别验收，不用六段新登记观测训练或校准。

- [六段前瞻登记](docs/V8_TRANSFER.md)必须在评分前核实两条 GitHub 引用、制图清单、关键模型和真实文件。执行 prospective_data 仅取得来源。严禁拿本批数据调整主版本。

- 第 75 节只对固定有序支持的覆盖和有符号深度矩给出区间保证。必须用真实光栅和量化重读，不得称整个系统已避免损伤。

- [第 73 至 74 节](docs/V8.md)的同图数据含两个系统，不可单方面替换读法。film 使用 deployment 第 0 轮公开 81 视角。组 clock 与回放耗时分开。

- 新的[保护后模型复跑](docs/V8_PROTECTED.md)为 odds 11，先看 protected_inference 和 protected_read。旧的 V8_REPLAY 使用 joint 11。两者不可互换。

- 第 71 节 validation 是附加八对冷启动，用 deployment 的相同 11 号，不增加独立场景。先看两组各自争用，再比各自时间与地图。

- [第 69、70 节](docs/V8.md)显示修复方程残差不改变主要结论。protected_public 只导出 TUM 训练的 odds 11。原始 joint 11 权重和命令另保留。

- 第 67 节的 10.316 倍仅两对无 GPU 重叠，第一对不足十倍。第 68 节 depth_modes 不改文件。不能把换读法的几何归给学习，也须对外部同时换读法。

- 第 66 节，stable_maps 在 deployment 验收后重建 44 份走廊图并对回原值；异常组合来自 residual_write，不许根据评价分数选点。

- [第 65 节](docs/V8.md)含 1,300 张实际对照和[22 段交互](results/v8/index.html#retained)。保护后对原地不动有增益，普通注意力可复现。走廊有 48 个组次的一阶残差过大，3 px 严格物体未解。

- [第 64 节](docs/V8.md)的 deployment 只在 residual_maps、训练和构造成功后执行。检查 odds、outer、none 与 go 的本次实图及容器负载。原生缓冲节约只属子程序。

- 第 62 至 63 节新增 compact_seed 的可选原生构造。peak_allocated 只计初图显存缓冲，不代替 NVML 进程树峰值。保留旧版生成和重放方式。

- 第 61 节的 residual_maps 先查 residual_fit 24 份权重与优化器。separate 已经保护和修色，shape 和 identity 各有单独作用。私有折只读汇总。

- [第 60 节](docs/V8.md)登记 8×3 个模型，residual_fit 步数 480。不要混用旧的 joint 与本批端点响应 joint。先核对相同受保护输入的 odds、plain、outer 和两种 pool。

- [第 58、59 节](docs/V8.md)核对保护后输入覆盖和触边消息。protected_color 先用写入修色，不读取评价相机。v8_bound 的消息只描述固定活动集的导数。

- 第 56、57 节先区分归档恢复与新训练输入。四组计时缓存为同磁盘硬链接，只读使用。protected_data 只是训练与开发输入，不能记为新模型。

- [第 53 至 55 节](docs/V8.md)和[31 组完整验收](results/v8/receipts.csv)。flow 的 10.447 倍为等权修色，显存峰值仍较大。isolate 联合减不编辑在物理保护前后从 +1.38661 到 +.00054 点，外置解关系反转。

- D57 在 v8 根先 source experiments/v8_env.sh，再 python -B -m experiments.v8_overview。完整字节重读 --full 在计时结束后执行。看[运行说明](docs/V8_RUN.md)区分封存、计时、已完成模型和活动会话。

- 第 52 节 isolate 的 separate 只指同阶段同输入未做学习动作。先看 flow 是否验收。检查 raw、guarded 的重复误差，评价其它控制前核对输入是否相同。

- [第 51 节](docs/V8.md)的 flow 独立重建按实际终图对比。untouched 只跳过学习操作。声称网络有用前另查冻结初图和候选后的实图。

- [第 49 至 50 节](docs/V8.md)已核同分辨率完整时钟。unit 9.99616 仍低于十倍。专用颜色传输的 adjoint 核对误差，不能沿用 complete 时钟。

- 第 48 节后的 complete 是 v8 原始输入复测，与 v7 同名旧目录无关。joint、guard、unit 均用同一 TUM 11 号模型，是否修色和权重不同。只能引用完整交付质量和对应时钟。

- 第 47 节 clearance 已核完。light 是附加校色，需读实际输出并在完整计时前分列。原用时 11.13 倍不用于新增算子。

- v8 第 46 节 clearance 在已计时原图上做干预，不能沿用原速度。检查 20 组建图、4 组读回和原图 SSE，再决定独立整段复测。

- 中文结果从 results/v8/index.html 读，v8_report --check 复核。write_pose 全部结束，见第 45 节。公开平均的相机回写真正终图未通过，不可作默认。

- 第 43 至 44 节 additional 完成。write_pose 使用新的分组提名和活跃帧，不能与原双组混算。新相机实际重投影，折级输入差和有无扰动的响应分开，原姿态也不是无误差真值。

- 第 41 节的 24 份模型和 296 张共享图已完成。完整相机变量归并不等于改写真正的轨迹。第 42 节 additional 仅用 v7 六个附加开发片段，必须核对既有外部和 compact 的图像与几何计数。

- TUM 预发布 iros-v8-20261231 已两次回读，见 V8_REPLAY。新程序的零额外优化 all 与 2,304 步走廊、物体颜色修订、shared 图和其余候选分别解读。

- v8 的 v8_check 已覆盖 polish，见第 39 节。推理复跑读 V8_REPLAY，NPZ 只对应 TUM 渲染监督联合 11 号，须先执行 v8_release_check。此文件不含物体、私人走廊或后续 shared 系列。

- 第 38 节 shared_maps 需要先验 shared_fit 的 24 个模型。每个片段有 37 份图，原组与额外 24 次迭代都要从文件重读；同一相机共享量仅是模型内部修正。

- 第 37 节 shared_fit 用按实际相机和点编号形成的图。piece、pose、surface、wrong 含义分开。先验按重复出现累积，8 步是近似，必须看解的残差和实图。

- 第 35 节是同图颜色、几何和细节的成套结果。第 36 节 polish 固定第 18 节的 TUM 学习终点，不能混入第 31 节物体网络。先核对 12 组拟合和 24 组读回。

- v8 第 34 节 color_fit 是仅重估 RGB 的额外步骤。保留逐点前 17 字节、重读计数与原始光学文件。每物体 32 份控制，不使用原速度。

- 第 33 节 contact_fit 与 contact_maps 已完成。v8_ray_check 复核 240 张图，内部 200 与原四段 177 不可合并。相对 compact、相对 outline24、相对无损伤正则分别分析。

- v8 实图复核入口 results/v8/figures/README.md。81 对图取自 budget 第 0 轮，与最初 12 部历史片子不同。用 v8_examples_check 核对六个示例和误差计数。

- 第 32 节 contact_maps 的 separate 是 outline24_near，8 个片段共 240 张新图，wide 有更高覆盖与运算。先查 contact_fit、contact_maps 实际回执。

- 第 31 节 contact_fit 18 份训练从随机初始化开始，不能与 TUM 的 ray_learn 或 refit 混看。监督三点按方向，实图按中心去重，候选覆盖先查 contact_data。

- 第 30 节 contact_data 的 20 个训练物体才有监督。内部四物体和原四段只读写入，均不属于新正式留出。方向归一是可选控制，早期算子未改默认。

- v8 第 28、29 节已核验 equity、support_transfer。第二批无 GPU 争用轮次为 1/2/3，首批为 0/1/2。四个内部物体 186/1,010，损伤仍多，不能与 166/2,330 合并。

- 第 26 节 v8_paired --check 复算 48 组敏感性。第 27 节 support_transfer 的 separate 只读第一组，不是早期两组。24 个源与四个内部评分按实际回执确认，旧留出仍排除。

- 第 25 节的 166/2,330 来自支撑面模型，3/79/77/7。圈内模型、v6 固定位置和全部物体分母分开。可运行 v8_ray_check。独立留出未开。

- v8 第 23、24 节为 plane 和 equity。扫描开发小试部分结果已可见。先检查 6 组支撑面文件和读回，再看低显存批次的独立 GOFusion 与实际新图。selected、capped、detail 各有自己的采样与预算。

- 第 22 节核对 boundary_scan 和 boundary_transfer。两者均已结束。17 个物体 3 px 的分母为 2,330，走廊三点和 v6 的 1,214 个固定位置另计。

- v8 第 21 节 budget 已完成，v8_cost_check 逐进程复算。前三轮无 GPU 争用，第四轮不能记作无争用。四行同批时钟只能计一次。十倍只在工作站批次，峰值显存和过近等未过。

- v8 第 20 节的 boundary_scan 与 boundary_transfer 按 budget 的完成回执串接。第二组等数槽位再分前后层，前半长度向下取整，三次渲染的速度不能从双组继承。

- v8 第 18 至 19 节。refit 和 rendered 已读回，公开段的提升未在私人重访重复。计时看 budget 的独立进程和 budget_score 真实输出。coarse 为 160，short 与 all 有额外高分辨率处理，不能把额外步骤省略或只报模型运行时间。

- v8 的 rendered 自动接续 refit，入口 v8_refit_fields。不用 tmux 数判断成功。先查 refit、rendered 两组退出码、12 份训练终点、19 组制图与 19 组评分，未齐不据部分地图改判。

- v8 第 15、16 节区分原 ray_learn 与实际渲染训练 refit。exposed 190 张图已计分。refit 使用同训练序列内部监督，held_write 不属于正式留出，需核对新权重、优化器和实际交付。

- v8 第 13 节的 342 份实图均已读。相机响应和写图分开，三折是单地点。第 14 节 exposed 取最多 32 个写入相机，第一组字节锁定。先查两批 19 个终点。

- v8 第 12 节核对 ray_learn 已完成的 12 组，ray_fields 分开检查 build 和 score。只在应用分支对 separate 用 vs_fix / vs_break，自身 compact 比较用 gained / harmed。走廊旧单图 map 与 compact 有差。

- v8 第 10 至 11 节对应 horizon 和 ray_learn。group_data 85 个任务通过。ray_learn 需检查 12 份模型和优化器以及后续实图，不用训练损失宣布第一项通过。

- v8 第 9 节为 RaySolver。先检查 group_data 的 85 份回执，特征只读写入，标签只来自 TUM 训练窗口的另外六视角。不得跨折复用私人标签，原 11 个对象不参与。

- 已结束的 v7 历史测速目录中部分 tracker/mav0 下的 fine.bin 与 coarse.bin 采用相同内容硬链接。只读复查，重跑必须在新的输出根中，切勿在这些历史文件上写入。三份 TUM 重复下载包已去除，解压数据全保留。

- v8 第 8 节 horizon 必须查 12 个写入和 24 个读回终点。small 和 local 步长不同，写入相机与读图相机分开，不能据首次遍历推断相机无效。

- v8 第 7 节 renderfit 18 个任务已完成。固定 X1 36.939% 需要 768 步，不可复用别的版本速度。相对等步平均深度只多约 0.152 点。只看原双组标准色读法仍有颜色损失。

- v8 第 6 节使用 renderfit 队列，六组写图全通过才评分。average 和 marginal 同时钟配置，不同目标。实际用时和同预算主张分开。

- v8 第 5 节有 exposure 12 份终点，运行 python -B -m experiments.v8_check。移动三折净正，四项合用反例明显。不得把单独颜色与中心改善合在一张图上汇报。

- v8 第一批 reobserve 已完成。v8_batch score 复验已有回执，不重复构图。使用 exposure 的退出码及每个相机的 quality、bands 核对结果。分清 map 和 separate 两种比较。

- v8 建图入口为 v8_env.sh 与 v8_batch build。两种证据流各三折，每折 6 份同容量地图。先核对 reobserve 的退出码、回执与 sealed，再判断是否需要接续。combined 仅指四种几何规则合用。

- 12 月 31 日从[唯一规划](docs/IROS_SYSTEM.md)、[全程审查](docs/V8_REVIEW.md)与[v8 实验](docs/V8.md)接续。v7 固定 b8bde65，SG_V7 是旧根，v8 的 SG_RUN 单独建立。保留原第 4 节、v3 基准及 v7 的 11 对象既有比较。走廊按另外两圈写入，每折独立，不跨折传模型或数据。只推无私有内容的汇总，切勿公开轨迹、私有摘要、图像或可逆地图。先核对实际回执再继续。

- 从[走廊结论](docs/V7_CORRIDOR.md)与[第 119 至 120 节](docs/V7.md)复核走廊，执行 python -B -m experiments.v7_cr_map_check。本轮另两圈观测建图，X1 固定相机与前帧校正分别读。cr_pair、cr_local 使用当前观测的分支只作诊断。cr_field 和 cr_banks 先制图封存再评分，后者同容量不等于同耗时。未通过综合替换条件。

- [走廊审计](docs/V7.md)第 119 节。先用 v7_cr_check 检查 5 张统计表，带 --live 只在设置 SG_RUN 的 D57 运行。cr_transfer 的密集重投影要读原始帧，oracle 和事后条件分组使用查询深度。不得当作独立地图或选点信号。

- 12 月 30 日晚核对 [第 118 节](docs/V7.md) 和当日日志。早晨 11 组队列已完成，旧的“等待”均属当时截面。只读复查，不要重复启动。正式留出仍封存为既有比较。

- 12 月 30 日按[工作日志](logs/2026-12-30.md)、[第 63 至 95 节](docs/V7.md)和[正式登记](docs/V7_TEST.md)接续。局部可行性和 joint_bounds 均读取旧开发目标，后者整段共用峰值。二者均不得用于写入和训练。deployed_maps、source_replay 和 returned_score 的输入、相机和指标不能混算。privatego 的六次完整返回均未通过原始微米级门槛，返回相机重放的表另列。看训练状态需逐组核对具体模型、校准与实际读回。
- O 三组训练权重及优化器已核对，第 117 节为最新训练截面。omap47 和 commonO47 须分别查原始终图与同后处理。继续使用 v7_overview 查看等待与成功，不能把研究组的权重数当作实图数。
- 先读[清晨判断](docs/V7_MORNING.md)和 [115 至 116 节](docs/V7.md)。72 时刻读图与 losscross 已逐项核对。原始出发图与扩展基底 base 有量化差异，不能直接合并。spreadprotect、movepair 只有几何。仍在 D57 跑的任务以实时回执为准。
- 第 113 至 114 节和[逐轮复查](results/v7/recovery.html)先看。commonstart11 是同写法首批实际入口。O 与 N 的估值标记不同，不能合看训练损失。returnquality 是 18 时刻，returnwatch 和 spread72 另对比其他写入与独立重访，losscross 逐像素核查。不同曝光的几何与外观分别验收。
- 从 [第 110 至 112 节](docs/V7.md) 分开核对开发质量 near__two、N/O、K 原生。fitpositions 和 finishpositions 属开发集，不能覆盖旧 54 组。commonstart11 是实际同后处理入口，commonN11 与 commoncheck11 的早期导入失败没有写图。N 从 nmap 看终点，O 从 oaudit 与 omap 分开看。真实重访另看 returnquality、nreturn 及对应折级损伤。
- N 真实重访正确入口为 `v7_counter_panel` 和 nreturn11/29/47。旧 nvisit11 是首帧自检计数失败，nvisit29/47 因旧依赖退出，不用它们作为完成标志。保留十组已签入地图与 counter_visit_11_first 记录。第 107 至 109 节区分新点限制、N 线性估算与真实重画标签。
- 第 105、106 节核对 B11 公开模型单段与复用，及逐中心成败。spositions 的原 54 组并集是冻结的。nvalue 核对的是线性响应收益，不能代替 nmap 交付。先用 v7_overview 查看本轮状态。
- [离线对照](results/v7/evidence.html)含场地等权与四段时钟，更新时间用 `python -B -m experiments.v7_report` 后再 `--check`。K 无争用配对和含重叠的全数据分开。只读 `v7_overview` 已包括 N 和原位形状复核。
- 第 103 节按 k_pairs、k_sensitivity 检查判定。N 的 nunit、nctest 为合成测试，npilot、nfit、naudit、nmap 分别为真实前向、训练和两级核验。同一程序的不同种子不可视作新场地。实图首选核对 flex、empty 和保持修改量的 swapped。
- 第 101 节为 I 的四段批处理。K 与服务另查各自的 foreign、unknown、重复批次及读回。K 首批存在重叠。spositions、dpositions 和 deposit 依赖三项计时，分开记录。
- 首次[留出结果](docs/V7_HELD.md)全量完成，v7_balance 和 v7_held_tables 均可只读重算。留出集不调参。第 99 至 100 节区分原位损伤和相对 compact 的损伤差。M 接八轮形状求解的 130 是原四段开发集，不能记给正式留出或注意力本身。otherviews 等待独立计时后自动复核。
- 留出评分发布凭据为 7291625f1a8c0af847a27038f0884c7278dd005a。先核验 heldscore 和 opened 签名，未验收时不据部分结果调参。第 97 节把对 protected 的差、对自身 empty 的差和三类编辑像素归因分开。sculpt 的 8 轮另计，不能合并原生速度。
- 12 月 30 日的留出清单见 [V7_TEST](docs/V7_TEST.md)。campaign 已生成 2,310 张图。使用发布清单的完整提交号核对 opened 签名和 heldscore 终点，已有结果先只读核查。不得按正式留出重新选模型或调整门槛。
- measured_route 和 neighbors_route 都用相同 18 个时刻和各自的 empty 对照。前者在走廊没有第二层共识，后者另取全体写入邻居。先核对第 94 节的固定像素交叉对照。neighbors 是更早的作业，nearall、naudit、crossverify 与 ntransfer 分开核对。
- 第 92 节 footprint 使用另一批 24 张配置，和原来的 54 个集合分别报告。moment_field 单图 strict 计一次 288 步，merge 计两次，M 原始图不含该优化。重访 clean 要同时查新增过近和细结构。
- [逐点复核](results/v7/positions.html)含 54 个已封存设置。lineage_3、lineage_7 只给序号和离散状态，无坐标。第 90 节的 211 是后验并集。M 需与 L 同系同种子比较，不能把基于两次 288 步优化的 contour_field 当作快速版本。
- [重访对照](docs/V7.md)第 87 节区分 gate_stable_raise_only 的整体收益和新增过近，分折必须相对同一 protected 复算。recverify 和 realroute 分别是老点变化限制与 18 时刻再观察，不能当作相同计算预算。H 21、K 15、L 15 均有终点，训练核对与实际地图分开。
- D57 先在 SG_RUN 已设置的仓库里运行 `python -B -m experiments.v7_overview`，再按[部署与训练说明](docs/V7.md)查看各自内容核验，不单看 tmux 数量。K/L 的 feedback 只改同一网络的消息。M 另训四种关系设置，按相同优化条件比较 L。原 riskblend 读取相机前失败，以 riskblend2 为准。
- K 的三组交付和全幅侧点分别见第 81 节。L 的 observed_apply 在写入抽样位置重读，不和 observed_field 查询混算。第 83 节的 riskblend 复用两个 288 步终点。J 解析对照名为 analytic_stable，学习池化保留 pooled_stable，历史冲突均在封存前被检查拦住。
- 第 80 节 halo_complete 取代首次 halo_inputs 的边界失败。kread29、kread47、haloaudit、lread11/29/47 均须看完成回执和实际终图。L 的测量限制在真实写入，不能注入虚拟视角。
- K 原生 k_system 和 k_cold 与 aperture_field 的中点图分开，后者 11 号的 k_trace 汇报直接提名路径。J 的 earned11 内参变量修复按 jtransfer11 → 29 → 47 核对，原 earned29/47 等待的是早期已失败的依赖，禁止据此重复训练。
- L 的 observed_packets、lopt 与 K 的 aperture_data、kopt 分开。后层猜对、受控恢复和实际写图要分别核对。k_equations 只比较方程，k_forward_11 仅核同包前向差异，两者都不能用作整段速度。
- [K 模型](experiments/v7_aperture_fit.py)使用 20 个训练与 4 个内部物体。读取 aperture_data、kopt11/29/47 和 kaudit11/29/47，随后 kmaps 与 kread 各三组。每组 52 个设置，检查八个开发对象，不要替换原登记主比较。apfit 最初命令有多余参数，未开始训练。virtual_trace 中 493 需要事先提示侧点，只作诊断，不能和无提示、已封图的 13 混算。
- 上轮[第 54 至 56 节](docs/V7.md)把使用查询深度的 camera_probe、前一帧定位 prior_score、独立构图 write_pose 和交叉读图分开。相机探针的旧输入求逆有一批中断，以 alignment2 和 alignmentaudit 的实际回执为准。三折旧 X1 离线参考相机本来有 6 个失跟。新外部走廊任务只公开折级计数，不可推送图像、位姿、可逆地图或私人文件摘要。
- [第 53 节](docs/V7.md)的 consequences / J 是额外开发试验，20 个物体用于训练，4 个用于内部校准。每种子 4,800 步。other_view、payoff 均不要对已登记的 11 个留出对象运行。核对源特征与另外六张图生成的标签分开。aligned_rays 取代初次的 ambiguity 诊断回执。
- [正式登记](docs/V7_TEST.md)已固定第 9,600 步的 63 份权重、11 个有效对象和每对象 210 图。制图与评分分开，先检查 D57 的 registered、opened.json、分组清单和两个 GitHub 引用。提交具体地图表、模型摘要和程序摘要并回读后，才允许用该提交重验开封。不得事后用留出组选择模型。参见[实现](experiments/v7_object_test.py)。
- 先核对 [G 实图失败与 I 设计](docs/V7.md) 第 39 至 42 节。G、H、I 终点分别在 ownership、competition、restoration。探针 effects 的 policy 和 restoration 分开计，前者监督的是实图可改进操作。先读 restpilot2、routecont 及对应训练和评分回执。最早的 restpilot 浮点阈值不用于决定外置控制是否进入中途求解。不得用开发集或局部梯度通过宣布三项创新成立。
- 公开第二批 11 号的[串行与跨段复跑](docs/V7_REPLAY.md)单列。全分辨率外部 11 段通过写入验收，和原低分辨率对照均须纳入留出。参照[第 38 节](docs/V7.md)、[查询隔离约定](docs/V7_TEST.md)。维护 serviceclock 及 compmapaudit 的实际接续回执。
- 此前读[第 33 至 37 节](docs/V7.md)和[对象登记](docs/V7_TEST.md)。ownership 与 competition 是两批不同的真实对象模型，前者可用 11 号在四个内部物体校准，后者另加颜色项。D57 遗留的 photo、comppilot、birthunit、resolution、route 都有独立修正记录。route_eval 首批五个名字不符的目录必须留存，routecont 接续成功回执，先读各日志确定是否需要补测。用相同帧相同分辨率时保留 desk2 的两次原始失败。所有大模型以真实交付和负例为准。
- 先核对 [v7 真实对象分组](docs/V7_TEST.md)、[第 22 至 27 节](docs/V7.md)及[唯一规划](docs/IROS_SYSTEM.md)。预发布对应第二批 11 号。精确消元 graph、scaled、第五批价值预测与新的相邻像素模型是不同制图路径。单独进程复测为 3.18 倍。不要把快速版计时套到数百步的光学拟合上。
- VisTa3D 本次固定 24 个训练片段（20 优化、4 内部验证）和 12 个留出对象。lobby_pterodactyl 在原版本缺独立内参，保留 NA，不代填。11 个有效留出的写入侧允许制图，首次评分需冻结权重和全部交付图，判据见登记。确认 D57 的 owners、ownlocal、ownverify 及其后继实际回执，勿重复启动。训练组 teacher.pt 绝不作为前向特征，保存状态与优化器。先检查 G/H 分支和本地改动，仅快进同步跟踪文件。
- 本轮从[唯一规划页首](docs/IROS_SYSTEM.md)、[v7](docs/V7.md)和[工作记录](logs/2026-12-29.md)进入。SG_RUN 是 v7 独立根。SG_V6 冻结 a454d6b。1,214 个中心为 v6 的同相机三深度匹配子集，不能当作训练监督、独立样本数或已知物理宽度。
- 上一轮从 [v6 跨视角实验](docs/V6.md)和[唯一规划页首](docs/IROS_SYSTEM.md)进入。D57 的 SG_V5 是 8e2fca6 对应的旧试验根，inputs、packets、witness 只读复用。SG_RUN 为新根。SG_V4 和 SG_V3 分别指更早两代，BASE 含义不变。保留原始回执、训练终点、优化器和来源。不自动重复训练。
- 先核对两批各 18 个终点和最后[两组配对](experiments/v6_check.py)。direct 与 prior 的 compact 各指本组起点。twice 使用源帧外两台写入相机同时验证中心和两侧。不要混用最初 aligned、空间分组 route、双确认终图和历史 v4 的时间与质量。SGX 文件的旧相机缩放说明见 v6。使用[复跑脚本](experiments/v6_run.sh)前检查对应数据与运行根，已验收任务优先只读复查。
- [v5](docs/V5.md)的 27 个训练终点与更早的暂停记录均作历史对照。
- v5 本轮已完成 27 个有效模型，首个无优化器更新的 fit 目录属失败记录。有效终点在 trained、competitive/trained、ablate/trained。先读[V5 报告](docs/V5.md)和规划页首。direct 与 prior 的 compact 代表各自初图。保持 v4 固定，核对上次作业后再决定新任务，不自动重训。
- 12 月 28 日研究者已授权 v4 重构、D57 并行验证及按回执自动接续。[基线](https://github.com/kaiwen123-yang/SplatGain/tree/baseline-v3-eb513a7) 固定 eb513a7。读[最新实验记录](docs/V4.md)和规划页首。SG_V3 为上轮只读输入，SG_RUN 为独立新根。不要把原先的暂停、旧交接估时作为当前指令。保留第 4 节原文、负结果和原地图。
- v4 首轮从 [V4 结果](docs/V4.md) 和 [复核程序](experiments/v4_release_check.py) 进入。原始、内存优化、剩余旧面保护的时钟依次存于 results/v4、其 repeat 和 guard_clock 子目录。保护版的私人折级结果不能并入未保护版。D57 保留冻结 v3 工作树和单独 v4 工作树。先查 receipts、退出码和末端表，禁止把历史脚本当成新的重跑指令。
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
