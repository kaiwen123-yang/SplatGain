# v3 学习更新算子的实现与对照

[唯一规划](IROS_SYSTEM.md) · [连续回放](../results/v3/learn/controls/summary.csv) · [相机和 D5 联合](../results/v3/learn/joint/summary.csv) · [封存 desk](../results/v3/learn/frozen/desk.csv) · [封存 xyz](../results/v3/learn/frozen/xyz.csv)

## 编辑的是哪一张地图

输入为排除每第 40 对后的 RGB-D 自主轨，按 0、8、16 等时刻向原 SeedMap 提交观测，首帧初始化，之后在一份待提交的完整地图上做可撤销编辑。保留表示提交标准融合结果，删除原有高斯和拒绝本次出生都用删除分支。每次从画面内的既有点与新生点各按光栅次序分层抽样，某类不足用另一类补齐。一个 1024 token 窗口选择 204 个待更新高斯，覆盖整幅图。它仅控制每次写入的一部分点。

每个位置保留活跃高斯、当前射线、前一关键帧、出生或替代提案和去掉该点后剩余的未覆盖射线信息。共享相机槽汇总相对运动和残差。普通 Transformer 使用全注意力，专用网络在每个位置的五类特征、附近三维高斯及共享相机间传递消息。邻接来自屏幕排序的有限邻域内取三维近邻。可见性偏置取该点在前后层合成中的权重。MLP 用同尺寸矩阵，包含全局平均池化。跨步状态经共享相机进入下一次更新。

每个点从投影附近的 2×2 射线取样，深度排序后分别冻结目标高斯前后的局部贡献。每个视角取至多 17 个近邻投影中心并排除目标自身。软光栅用尺度、局部朝向、颜色和深度的可导投影，损失含颜色、深度与未覆盖项。引入该近似是为了用相同邻居计算保持、连续编辑、删除和分裂的反事实。点间共同遮挡可能改变真实排序。所有结果都经原 640×480 Tiled 完整地图重渲染，几何用累计不透明度第一次达到 0.5 的深度。

连续量是中心、旋转向量、对数尺度、不透明度 logit 和颜色，共 13 维。相机为世界到相机变换的六维左增量。它按最新一次融合的权重反向分摊到选择接受修改的点。物理上的分裂保持均值，沿最大轴分开，并在重合时保持光学厚度。输入、输出与后续地图均保存真实参数。删、分后存储行重排，返回父行索引。跨帧永久 ID 与锚管理由 C6 路径单独提供。

## 共享相机消元与数值边界

初始观测为首条射线的观测深度与合成深度沿观测法向的距离，法向从传感器局部差分求得，深度断层回退至相机深度轴。局部线性化取 A 的第 i 行为 [nᵀ, (p × n)ᵀ]。每个位置用删除或分裂在同一固定射线上造成的合成深度变化作为 B 的局部列。仅在本局部线性化中，一列作用于一行。结构删除导致完全缺失时，深度矩用下限保护，真实缺失成本另由渲染损失决定。

对于 K = AᵀWA + Λ，以正阻尼 Cholesky 同时求 K⁻¹AᵀWr 和 K⁻¹AᵀW。对角位置的单独收益为 bᵢ(Pr)ᵢ − bᵢ² Pᵢᵢ/2，其中 Pᵢᵢ = wᵢ − wᵢ² Aᵢ K⁻¹ Aᵢᵀ。对联合软提案 b = Ba，先解 Δx = K⁻¹AᵀWb，得到 Pb = W(b−AΔx)，从而得到 bᵀPr − bᵀPb/2。全帧共用一次六维解，不构造射线数平方的矩阵。正权重、阻尼、增量、延迟收益和传播请求由网络预测。硬提交用四个动作的最大得分，后续位姿传播单列，默认不传播。

双精度测试逐项对照显式 P、有限差分和自动微分，另检验不可分解矩阵拒写、朝向及光栅梯度、稳定快照、错误步恢复和去未来损失。每次写入校验原位置和身份。以下命令使用项目根目录和已有依赖。

~~~bash
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s tests -p 'test_v3_learn.py' -v
~~~

## 实测对照

四臂均为自主跟踪，seed 是原融合，analytic 是共享相机再估计加局部有界梯度，adam 是 8 步局部投影 Adam，lm 是一次阻尼 Gauss-Newton 近似，使用 13 列前向微分雅可比。后三臂均可增删或分裂。相同的传感器时间、204 个位置与 4 类动作限制不等于相同耗时。下表为全图末次渲染，百分数按总有效深度合并，缺失记错。

| 场景与方法 | 2 cm | 5 cm | 10 cm | 过近 | 边缘 2 cm | PSNR dB |
|---|---:|---:|---:|---:|---:|---:|
| desk 原始 | 26.77 | 59.99 | 79.91 | 15.39 | 12.74 | 12.346 |
| desk 解析 | 26.80 | 59.84 | 79.92 | 15.36 | 12.62 | 12.354 |
| desk Adam | 26.59 | 59.69 | 79.85 | 15.51 | 12.32 | 12.313 |
| desk LM | 26.78 | 59.81 | 79.90 | 15.36 | 12.33 | 12.341 |
| xyz 原始 | 42.83 | 76.43 | 85.80 | 9.94 | 19.34 | 14.742 |
| xyz 解析 | 42.08 | 76.54 | 86.06 | 9.63 | 18.92 | 14.743 |
| xyz Adam | 43.32 | 76.59 | 85.89 | 9.85 | 19.18 | 14.689 |
| xyz LM | 42.10 | 76.52 | 86.04 | 9.65 | 19.07 | 14.717 |

**同候选单次干预。** 另从原始轨迹封存 33 个不重叠查询前的最后一次写入，四臂共享同一输入摘要与待编辑 ID。每次写回和落盘完成后才读取查询。Adam 在 desk 2 cm 修复 2429、破坏 1751，净增 678，在 xyz 修复 1497、破坏 1642，净减 145。解析法两段分别净增 181 和净减 421，LM 分别净增 178 和净减 308。Adam 单次局部结果的方向与持续回放的末图方向在两段都相反。单次和持续的地图、查询时域都不同，不能将差异直接归因于反馈。

**联合路径。** 固定 C3W 轨迹，选择是否连续编辑，最后统一对全部已见的关键帧做 D5 的 32 步窗口优化。到达前分数未使用该末端优化。末图在首帧坐标系下，未加局部编辑的 desk 2 cm 为 21.07%，xyz 仅 5.33%。xyz 的 10 cm 仍为 42.19%。该轨迹下，即使激活 Adam，xyz 的 2 cm 也只到 5.56%。D5 的给定位姿结果不能外推到有漂移的轨迹。保留这组反例。

## 对照复跑

设 TUM 指向解压根目录，BASE 中 desk_40、xyz_40 为原始相邻法的留出轨迹。OUT 需为空目录。联合对照将 track 改为相应 C3W 轨迹，增加 --final-refit 32，另需 D5 的 gsplat 环境。输出的 events.csv 含并发开发阶段的计时，仅供运行排障。

~~~bash
for s in desk xyz; do
  for a in seed analytic adam lm; do
    python -B experiments/v3_learn_eval.py --root "$TUM" --scene "1_$s" \
      --arm "$a" --track "$BASE/${s}_40/track.csv" --folder "$OUT/1_${s}_${a}_0"
  done
  python -B experiments/v3_learn_frozen.py both --root "$TUM" --scene "1_$s" \
    --track "$BASE/${s}_40/track.csv" --folder "$OUT/frozen/$s"
done
python -B experiments/v3_learn_report.py --source "$OUT" --target "$OUT/report" \
  --jobs seed analytic adam lm --label adjacent
~~~

**历史锚改动后的末图。** 另取 C6 真实修订后的各锚与 D5 第 32 步地图，按原支持像素等间隔选择位置，依据永久 ID 跨帧去重。多次选中时只采用最后支持锚的动作。对照采用同一终态全部已见观测，一次性提交，用封存后的原始查询评分，未进行在线传播。[desk](../results/v3/learn/anchors/desk_terminal_summary.csv) 与 [xyz](../results/v3/learn/anchors/xyz_terminal_summary.csv) 的 2 cm 分别为 22.67%、10.87%。Adam 在 xyz 修复 75687、破坏 20638，正确率达 12.11%，但过近率由 1.59% 至 1.67%，desk 正确率降至 22.46%。这个试验的 seed 代表进入编辑器的 C6+D5 末图。它不能替代独立的原始 SeedMap 对照。

~~~bash
for s in desk xyz; do
  for stage in prepare run; do
    python -B experiments/v3_learn_anchors.py "$stage" --scene "1_$s" --root "$TUM" \
      --map "$OPT/${s}_C6/D5_k32.npz" --anchors "$TRACK/$s/C6/anchors.npz" \
      --cache "$OUT/anchors_cache/$s" --folder "$OUT/anchors/$s"
  done
done
~~~

## 真实训练数据和容量边界

首组使用 TUM freiburg3_long_office_household。只读事先排除 39、79 等查询后的传感器轨迹，查询图、动捕参考和扫描真值不进训练。全部 freiburg1 序列保留给开发评估，同一办公室内的两段不能当作两个独立泛化场景。freiburg2 的 xyz 和 desk 一并归入训练侧。训练窗口、权重和可恢复优化器留在本地。

[窗口清单](../results/v3/learn/preflight/windows.csv)逐个记录上一、当前、下一已接受关键帧、输入轨迹和候选 ID 摘要。fr3 有 2488 个同步对，留出 62 个，2426 次自主跟踪接受 2425 次。按第 8 对的建图节奏，311 个待建图时刻产生 309 个三帧窗口。均匀取 96 个窗口，每个缓存 1638 个位置，总计 157248 个候选位置，其中新生 78252 个。按训练步与种子确定等间隔子样本相位，1024 token 取 204 个位置。训练只让未来观测提供损失。缓存包含真实 Adam-8 中间迭代、一阶与二阶矩。每步等概率抽取两个干净状态、一个半程状态和一个逆向错误状态中的一个，后两项均以剩余校正作恢复目标。逆向错误来自真实传感器图上的人为干预。

[首轮](../results/v3/learn/preflight/first_incomplete.csv)在 24 层 1024 token 的随机初始化没有改图。原检查把合法的全保持抛为异常，首轮只写出了前 8 条。保留这次失败。[同帧同种子复测](../results/v3/learn/preflight/capacity_post.csv)分开记录初始化和一次预定训练步后的硬动作。[第三轮审计](../results/v3/learn/preflight/capacity_audit.csv)再记预算约束前的动作、连续量均方根和地图 SHA-256。以最后一张表的 kept_initial 为初始化未改图，按 changed 与 post_changed 分别判断。第二轮的 ok 仅表示该档在训练前后至少有一次改图。前两轮与第三轮公共字段剔除时间和状态定义后，12 层 8192 token 的梯度范数为 32.578472 与 32.577721，保留误差，不主张位级一致。

| 深度 | 参数数 | 1024 token | 2048 | 4096 | 8192 |
|---|---:|---:|---:|---:|---:|
| 6 | 43200803 | 0.668 | 1.046 | 1.826 | 3.382 |
| 12 | 85728035 | 1.310 | 1.958 | 3.414 | 6.321 |
| 24 | 170782499 | 2.593 | 3.784 | 6.591 | 12.200 |

表中为 RTX PRO 6000 Blackwell Server Edition、PyTorch 2.8.0+cu128、宽 768、12 个头、单张真实训练窗口前向、反向和 AdamW 第一次更新的 PyTorch 峰值分配 GiB。编码器线性层使用 BF16 自动混合精度，主参数和相机求解为 FP32。计时来自并发开发，显存不含整机占用与完整训练缓存。每种深度在 1024 token 检验序列化模型、优化器和继续下一步，恢复前后损失差为 0。

第 8 对初始化时，24 层四档连续提案归一化均方根约 0.46，所有离散选择都保持原融合。一次优化后同一训练样本的 1024 token 档全部请求分裂，2048 档全部选择连续编辑。上限前后分别见 raw 与实际硬动作。该现象反映初期决策失衡，只能说明梯度和真实写回通路可用。

~~~bash
s=3_long_office_household
for kind in capacity build; do
  out="$OUT/cache"
  if [ "$kind" = capacity ]; then out="$OUT/capacity_audit.csv"; fi
  python -B experiments/v3_learn_packet.py "$kind" --scene "$s" --root "$TUM" \
    --track "$BASE/${s}_40/track.csv" --output "$out"
done
for route in full no_history; do
  python -B experiments/v3_learn_train.py teach --cache "$OUT/cache" \
    --scenes "$s" --samples 96 --route "$route"
done
python -B experiments/v3_learn_manifest.py --scenes "$s" --track-root "$BASE" \
  --cache "$OUT/cache" --output "$OUT/windows.csv"
~~~

## 从训练窗口到持续写回

[首次三种子训练](../results/v3/learn/train_fr3/fit.csv)和[每 32 步曲线](../results/v3/learn/train_fr3/curves.csv)来自九次独立拟合。geo 为带可见性与稀疏邻接的几何模型，plain 为全注意力模型，mlp 为池化感知机。每个模型 6 层、宽 768、12 个头对应的分块宽度、43200803 个参数，1024 token，使用相同输入、消元与动作接口。AdamW 学习率 0.00008，权重衰减 0.01，梯度范数上限 1，每次 384 步，每 128 步写可恢复检查点，种子为 11、29、47。每步只取一个窗口，在不换拓扑的两次展开间重新计算可导参数、合成残差和相机记忆。训练时不把第一次动作直接硬删后再对不一致的行号求梯度。持续评估时每个关键帧只调用一次网络，硬编辑真实地图，再在下一次写入重新配对。相同输入时刻的多步训练和跨时刻的连续写图有分布差异。

监督使用当前、前一关键帧和后续传感器建图帧的 1、0.5、1 倍局部重建成本。动作标签来自同一前缀的 Adam-8 更新与克隆渲染对比，增量监督取其剩余步。分裂额外代价 0.002，其他非保持动作 0.0005。监督四类动作交叉熵、连续量平滑 L1、概率加权重建差、延迟收益与传播请求。传播请求由训练时一次校正对后续局部损失的影响给出代理标签，没有使用真值姿态。该标签不能确定长期位姿修正是否应当传播。

三个种子的干净、半程、逆向错误抽样次数在三种架构逐种子一致。几何网络前 32 步平均训练损失为 1.864、1.668、1.886，最后 32 步为 0.902、0.975、1.012。普通注意力为 0.868、0.944、0.895。训练协议本身可运行，训练目标改善不能代替开发集和未见空间的真实地图比较。

~~~bash
python -B experiments/v3_learn_batch.py fit --scenes 3_long_office_household \
  --cache "$OUT/cache" --preflight "$OUT/capacity_audit.csv" --fit "$OUT/first" \
  --steps 384 --seeds 11 29 47
python -B experiments/v3_learn_report.py --source "$OUT/first" --label fit \
  --jobs geo plain mlp --target "$OUT/train_fr3"
python -B experiments/v3_learn_batch.py eval --root "$TUM" --track-root "$BASE" \
  --fit "$OUT/first" --output "$OUT/first_eval" --dev desk xyz desk2 room
~~~

批处理逐项核实完成文件，失败后先保存异常记录，再从模型和 AdamW 状态继续。样本由训练步与种子重建。基础数据与模型权重不入库。

## fr3 训练后对 fr1 两段开发轨迹的三种子实测

[按架构和控制汇总](../results/v3/learn/fr3_main/mean.csv) · [同种子差值](../results/v3/learn/fr3_main/paired.csv) · [全部查询](../results/v3/learn/fr3_main/scores.csv) · [动作明细](../results/v3/learn/fr3_main/events.csv) · [七种消融的训练曲线](../results/v3/learn/train_ablations/curves.csv)

| 序列与模型 | 末图 PSNR | 命中 L1 cm | 2 cm | 5 cm | 10 cm | 过近 | 末图平均点数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| desk 几何 | 12.342 | 9.407 | 26.678 | 59.794 | 79.827 | 15.544 | 214984 |
| desk 全注意力 | 12.347 | 9.401 | 26.644 | 59.764 | 79.853 | 15.493 | 215602 |
| desk 池化 MLP | 12.338 | 9.415 | 26.608 | 59.739 | 79.821 | 15.550 | 216273 |
| xyz 几何 | 14.741 | 7.740 | 44.338 | 76.718 | 85.975 | 9.781 | 158866 |
| xyz 全注意力 | 14.731 | 7.738 | 44.123 | 76.839 | 86.054 | 9.683 | 161470 |
| xyz 池化 MLP | 14.736 | 7.726 | 44.481 | 76.840 | 86.032 | 9.722 | 161213 |

每次独立累计查询有效射线再取种子均值，确定性基线不复制三份。几何模型相对全注意力的 2 cm 在两个场景都是三种子两胜一负，desk 差异在 −0.165 至 +0.154 个百分点，xyz 在 −1.053 至 +1.031 个百分点。xyz 种子平均的 2 cm 比原始融合高 1.51 个百分点，低于 MLP，且三种子 5 cm 全部低于全注意力。desk 三方案均低于原始融合的 2 cm。尚未识别稳定的几何结构独立优势。

**动作分布暴露的问题。** 这两段中三个架构和三个种子都没有选择过保持，也没有请求传播。每个位置仍然只能提交一种动作。网络选出分裂、删除、原位置更新，分裂分支还会写入连续参数。几何模型 desk 和 xyz 平均分裂 7416 和 5133 次，拒绝出生 534 和 1516 次。在线时每次分裂上限为 256，在 1024 token 的 204 个位置下没有触顶。平均末图较原程序多约 5196 与 3425 个点。各臂第一处干预后独立发展，持续分数含拓扑和输入分歧，不能归为等点数或等耗时的改进。

消融均以 11 为种子重新训练 384 步。no_history 关闭历史视图与跨步状态，并独立用当前帧重建教师。no_camera 关闭共享位姿修正和稀疏相机边。no_competition 清除提案特征和竞争项 B。no_solve 令 A 为零，保留单点直接收益。no_future 不用后续观测计算目标。wrong_visibility 错位合成权重偏置。off 使用逐 token 非线性替代注意力通信，各自保留递归头和共享求解器。分别报告训练曲线和闭环实测。

~~~bash
python -B experiments/v3_learn_report.py --source "$OUT/first_eval" --target "$OUT/fr3_main" \
  --jobs geo plain mlp --label fr3
python -B experiments/v3_learn_compare.py --inputs "$OUT/report" "$OUT/fr3_main" \
  --target "$OUT/fr3_main"
python -B experiments/v3_learn_batch.py fit --scenes 3_long_office_household \
  --cache "$OUT/cache" --preflight "$OUT/capacity_audit.csv" --fit "$OUT/first" \
  --steps 384 --seeds 11 --jobs no_history no_camera no_competition no_solve no_future wrong_visibility off
~~~

## 混合训练运行接口

在三个训练序列均有解压传感器输入和独立相邻跟踪记录后，以下命令核对时间、角色、输出与失败分母，逐个建立窗口和教师。若已有独立准备进程，可用 --prepare-markers 指向存有 prepare-场景名.exit 的工作目录，成功状态为 0。程序会等输入落盘、验证窗口清单、检查实际空闲显存，再串行执行训练矩阵。每个种子和架构独立保存，执行相同命令时跳过完整项并恢复未完成项。等待以文件状态为准，不按时长中止任务。默认每个训练序列取 96 个时间分散窗口，576 步均匀轮转，96 步留一次恢复点。

~~~bash
python -B experiments/v3_learn_mix.py --root "$TUM" --track-root "$BASE" \
  --cache "$OUT/cache" --preflight "$OUT/capacity_audit.csv" --output "$OUT/mix"
~~~

## 修订历史锚并完成 D5 后再编辑

取前文完全相同的 C6+D5 末图和 D5 第 32 步的图摘要，逐个锚读取支持像素，全部九个模型共用同一候选包。[desk](../results/v3/learn/fr3_anchors/desk_terminal_summary.csv) 共 14484 次提议，按永久 ID 取最近支持后有 13731 个独立位置。[xyz](../results/v3/learn/fr3_anchors/xyz_terminal_summary.csv) 为 19992 次提议、17844 个位置。任何分支每个唯一点最多分裂一次。此处整张图一次性提交，分裂上限为唯一候选数，和每个关键帧独立写回的拓扑权限分开报告。

| 末图指标 | 未作后编辑 | 解析 | Adam-8 | LM | MLP | 全注意力 | 几何 |
|---|---:|---:|---:|---:|---:|---:|---:|
| desk 2 cm | 22.675 | 22.727 | 22.463 | 22.604 | 22.440 | 22.507 | 22.547 |
| xyz 2 cm | 10.867 | 10.831 | 12.114 | 10.972 | 11.749 | 11.511 | 11.556 |

模型按三个种子取均值。几何网络在 desk 和 xyz 平均增加 8733 和 11126 个点。两段的命中深度 L1 均下降，但过近率上升。xyz 的 2 cm 仍低于 Adam 和 MLP，且受首帧坐标系下的长期漂移影响，未证明锚修订后的独立网络增益。

~~~bash
args=()
for arm in geo plain mlp; do
  for seed in 11 29 47; do
    args+=(--checkpoint "${arm}_${seed}=$OUT/first/${arm}_${seed}/model.pt")
  done
done
for s in desk xyz; do
  python -B experiments/v3_learn_anchors.py run --scene "1_$s" --root "$TUM" \
    --map "$OPT/${s}_C6/D5_k32.npz" --anchors "$TRACK/$s/C6/anchors.npz" \
    --cache "$OUT/anchors_cache/$s" --folder "$OUT/anchored_fit/$s" --controls "${args[@]}"
done
~~~

## 退化来源、七项消融和独立支持复核

[一阶训练标签审计](../results/v3/learn/verify/teacher_labels.csv)在 CPU 逐步重建原来的种子、窗口位置、错误状态和当前加未来的目标。三种子共 235008 个首步位置，其中 12470 个保持、81294 个连续编辑、23051 个删除、118193 个分裂。保持只占 5.31%，分裂占 50.29%。68080 个位置上，最优和次优的局部成本相差至多 0.001。加入训练专用的下一建图帧会改变 43111 个位置的动作标签。这里只审计展开第一步，CPU 复算也可能有近等价选择的数值差异。训练分布偏向改动，不能单独解释模型的零保持现象。

[按相同种子重新训练再闭环评估](../results/v3/learn/fr3_ablations/summary.csv)得到的末图 2 cm 如下，单位为百分数。每项只用种子 11，训练和开发阈值未按这张表重选。

| 序列 | 完整几何 | 去历史 | 去相机 | 去竞争 | 去消元 | 去未来 | 错配可见性 | 关闭注意力消息 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| desk | 26.600 | 26.570 | 26.554 | 26.575 | 26.801 | 26.691 | 26.599 | 26.840 |
| xyz | 45.053 | 45.091 | 45.081 | 44.755 | 44.274 | 44.786 | 45.245 | 43.454 |

去消元和关闭消息都使 desk 更好、xyz 更差。错配合成权重后 xyz 的 2 cm 反而更高。当前证据不足以将个别增益归因给可见性偏置、共享相机或注意力。

**在不引入额外预测头的情况下复核写回。** 首轮实测零保持后，在同一批预训练权重上加一次独立拒绝试验。先算当前与前一建图帧的重建成本，要求含动作代价的成本严格改善。再用前两次建图时刻的独立历史视角检查局部重建是否受损，投影不在画面内时不做第二项否决。只允许把提案撤回为保持，不能改选到另一动作。[逐写入记录](../results/v3/learn/verify/events.csv)保留请求、两次拒绝和无画面支持的数量。该历史摄像机对应的像素没有进入本次预测器，但循环状态和地图本身已经见过历史。因此它属于传感器内的交叉检查，不能当作盲测。

[种子 11 复测](../results/v3/learn/verify/summary.csv)中，几何模型 desk 共请求 14484 次，第一项拒 4683，独立历史拒 2462，保留 7339 次编辑。xyz 请求 19992 次，分别拒 8990 和 2659，保留 8343 次。desk 末图 2 cm 从 26.60% 到 26.86%，过近 15.54% 到 15.47%。xyz 的 2 cm 从 45.05% 到 43.98%，过近从 9.86% 到 9.73%。该额外判据未同时改善两段的精细几何。

~~~bash
python -B experiments/v3_learn_labels.py --cache "$OUT/cache" --scenes 3_long_office_household \
  --output "$OUT/teacher_labels.csv"
python -B experiments/v3_learn_batch.py eval --root "$TUM" --track-root "$BASE" \
  --fit "$OUT/first" --output "$OUT/first_eval" --seeds 11 \
  --jobs no_history no_camera no_competition no_solve no_future wrong_visibility off
for s in desk xyz; do
  for arm in geo plain mlp; do
    python -B experiments/v3_learn_eval.py --root "$TUM" --scene "1_$s" \
      --track "$BASE/${s}_40/track.csv" --verify --arm "$arm" \
      --checkpoint "$OUT/first/${arm}_11/model.pt" --folder "$OUT/verify/1_${s}_${arm}_11"
  done
done
~~~

## 12 和 24 层的实际训练

除单步容量预检外，[12 层](../results/v3/learn/d12/summary.csv)与[24 层](../results/v3/learn/d24/summary.csv)各训练 384 步。与既有几何网络种子 11 共用 fr3 的 96 个窗口、相同 Adam-8 教师、两步展开、宽 768 和 1024 token。训练矩阵要求真实优化一步后通过硬写与同深度恢复，随机初始化未编辑另列为 kept_initial。24 层初始化全保持的事实仍保留。两套真实训练时 PyTorch 观测峰值分配 3143741952 和 6005281280 字节，能与单步预检的峰值不同。

| 深度 | 训练末 32 步损失 | desk 2 cm | desk PSNR | xyz 2 cm | xyz PSNR | xyz 分裂 |
|---|---:|---:|---:|---:|---:|---:|
| 6 | 0.902 | 26.600 | 12.332 | 45.053 | 14.738 | 8200 |
| 12 | 0.983 | 26.758 | 12.342 | 44.503 | 14.730 | 11745 |
| 24 | 1.053 | 26.315 | 12.337 | 45.298 | 14.692 | 11882 |

24 层在 xyz 的精细几何较好，在 desk 下降，xyz 颜色也下降。24 层在 xyz 的末图 166508 点，较原融合多 11067 点。增加容量没有表现出单调收益。只有一个种子、固定步数，不能推出等时结果。

~~~bash
for d in 12 24; do
  python -B experiments/v3_learn_batch.py fit --cache "$OUT/cache" \
    --scenes 3_long_office_household --preflight "$OUT/capacity_audit.csv" \
    --fit "$OUT/d$d" --steps 384 --depth "$d" --jobs geo --seeds 11
  python -B experiments/v3_learn_batch.py eval --root "$TUM" --track-root "$BASE" \
    --fit "$OUT/d$d" --output "$OUT/d${d}_eval" --jobs geo --seeds 11
done
~~~

## 四条同一办公室开发轨的完整对照

[desk2 和 room 控制组](../results/v3/learn/extended_controls/summary.csv) · [九个拟合权重的附加序列实测](../results/v3/learn/fr3_extended/mean.csv) · [每种子配对](../results/v3/learn/fr3_extended/paired.csv)

在上述两条轨迹外，以原样的九组权重重放另两条留出轨。模型和控制合计 4 条轨迹 × 13 种运行，保留 5434 次预定写入与 2106 行到达前和末图评分。desk2 的 605 个跟踪输入中只接受 451 个，在 78 次预计融合中仅 59 次有位姿，19 次空缺仍原样保留；15 个查询全部计分。room 的 169 次写入和 33 个查询完整保留。不同轨迹共享物理空间。

| 末图 2 cm 百分数 | SeedMap | 解析 | Adam-8 | LM | MLP | 全注意力 | 几何 |
|---|---:|---:|---:|---:|---:|---:|---:|
| desk | 26.767 | 26.804 | 26.588 | 26.776 | 26.608 | 26.644 | 26.678 |
| xyz | 42.828 | 42.077 | 43.322 | 42.104 | 44.481 | 44.123 | 44.338 |
| desk2 | 20.143 | 20.064 | 20.058 | 20.070 | 20.118 | 20.068 | 20.053 |
| room | 8.948 | 9.077 | 9.199 | 8.845 | 8.943 | 8.802 | 8.842 |

几何模型相对原始融合只在 xyz 改善 2 cm。room 的精细指标均很低，几何模型过近率从原始 48.73% 升到三种子均值 49.97%，命中 L1 从 41.65 cm 增到 43.29 cm。种子 47 的 room 2 cm 只有 8.086%，过近 52.119%。这两条附加实测没有消除长期漂移和丢跟问题。四轨声称独立优势所需的跨空间、同资源证据仍然不足。

~~~bash
for s in desk2 room; do
  for arm in seed analytic adam lm; do
    python -B experiments/v3_learn_eval.py --root "$TUM" --scene "1_$s" \
      --arm "$arm" --track "$BASE/1_${s}_40/track.csv" \
      --folder "$OUT/first_eval/1_${s}_${arm}_0"
  done
done
python -B experiments/v3_learn_report.py --source "$OUT/first_eval" --dev desk2 room \
  --target "$OUT/extended_controls" --jobs seed analytic adam lm --label adjacent
python -B experiments/v3_learn_report.py --source "$OUT/first_eval" --dev desk2 room \
  --target "$OUT/fr3_extended" --jobs geo plain mlp --label fr3
python -B experiments/v3_learn_compare.py --inputs "$OUT/extended_controls" "$OUT/fr3_extended" \
  --target "$OUT/fr3_extended"
~~~

## 展开长度与推理可编辑位置

**恢复状态复核后的更正。** 下方旧表中的一步展开训练只执行一次前向，记忆投影未获得梯度，旧回放却传入了前一帧状态。该行保留为接口失配反例，不能用于展开长度排名。现在按检查点自动禁用未训练的记忆投影，复现旧行为须显式传入 --memory legacy。两步与四步组均实际训练了记忆投影。

[一步展开](../results/v3/learn/u1/summary.csv)和[四步展开](../results/v3/learn/u4/summary.csv)仅更改训练时的展开次数。其余沿用几何模型种子 11、384 个优化器步、6 层、宽 768、1024 token。对照组的展开为两步。每个试验在部署回放时仍然每次只调用一次网络。

| 展开次数 | desk 2 cm | desk PSNR | xyz 2 cm | xyz PSNR |
|---|---:|---:|---:|---:|
| 1 | 26.730 | 12.321 | 45.181 | 14.705 |
| 2 | 26.600 | 12.332 | 45.053 | 14.738 |
| 4 | 26.619 | 12.350 | 44.237 | 14.747 |

四步的颜色较好，但 xyz 2 cm 回退。相同训练步数下计算量随展开增长。

[固定权重的推理位置预算](../results/v3/learn/token/summary.csv)另外比较同一训练好的两步展开检查点。改变窗口会改变候选覆盖与注意力关系。超出允许分裂数量的提案按分裂相对其余最高分的优势排序，超限者只提交母点的连续修改。所有查询采用原始分辨率与同一有效分母。

| 序列 | token | 每批可改位置 | 分裂上限 | 请求分裂 | 实际分裂 | 末图点数 | 2 cm | 过近 | PSNR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| desk | 1024 | 204 | 256 | 9336 | 9336 | 217603 | 26.60 | 15.54 | 12.33 |
| desk | 1024 | 204 | 0 | 9409 | 0 | 209881 | 26.46 | 15.55 | 12.33 |
| desk | 2048 | 409 | 256 | 18493 | 15260 | 222204 | 26.41 | 15.70 | 12.34 |
| desk | 4096 | 819 | 256 | 35683 | 15931 | 222567 | 25.93 | 15.92 | 12.33 |
| desk | 8192 | 1638 | 256 | 69072 | 16872 | 223169 | 24.89 | 16.21 | 12.27 |
| xyz | 1024 | 204 | 256 | 8200 | 8200 | 162918 | 45.05 | 9.86 | 14.74 |
| xyz | 1024 | 204 | 0 | 8141 | 0 | 156980 | 44.24 | 9.72 | 14.72 |
| xyz | 2048 | 409 | 256 | 16085 | 15166 | 169014 | 46.53 | 9.69 | 14.68 |
| xyz | 4096 | 819 | 256 | 30575 | 21493 | 176611 | 48.69 | 9.44 | 14.61 |
| xyz | 8192 | 1638 | 256 | 57473 | 24800 | 181185 | 51.53 | 9.24 | 14.41 |

相同分裂上限下，扩大推理窗口对两段精细几何产生相反影响。xyz 的 2 cm 改善伴随颜色退化和点数增加，desk 的精细几何与过近均变差。8192 token 是把同一套 1024 token 权重直接用于更多位置；没有据此宣称较长序列训练优势或同耗时优势。1024 token 关闭分裂后，xyz 的 2 cm 降低 0.81 个百分点，过近也更少。

~~~bash
for n in 1 4; do
  python -B experiments/v3_learn_batch.py fit --cache "$OUT/cache" \
    --scenes 3_long_office_household --preflight "$OUT/capacity_audit.csv" \
    --fit "$OUT/u$n" --steps 384 --unroll "$n" --jobs geo --seeds 11
  python -B experiments/v3_learn_batch.py eval --root "$TUM" --track-root "$BASE" \
    --fit "$OUT/u$n" --output "$OUT/u${n}_eval" --jobs geo --seeds 11
done
for t in 1024 2048 4096 8192; do
  cap=256
  if [ "$t" = 1024 ]; then cap=0; fi
  for s in desk xyz; do
    python -B experiments/v3_learn_eval.py --root "$TUM" --scene "1_$s" --arm geo \
      --checkpoint "$OUT/first/geo_11/model.pt" --track "$BASE/${s}_40/track.csv" \
      --eval-tokens "$t" --max-splits "$cap" --folder "$OUT/token/1_${s}_geo_$t"
  done
done
python -B experiments/v3_learn_budget.py --baseline "$OUT/first_eval" \
  --source "$OUT/token" --target "$OUT/token_report"
~~~

**等 token 的强对照。** 固定原来的三套种子 11 权重，再在同一推理窗口和分裂上限下复跑[普通和 MLP](../results/v3/learn/wide/summary.csv)。8192 token 下，xyz 2 cm 几何为 51.535%，高于普通注意力 45.652% 和 MLP 48.622%。但 10 cm 分别为 86.570%、86.991% 和 86.662%，几何网络过近率最高，点数也最多。desk 上几何网络的 24.892% 低于普通的 26.134% 和 MLP 的 25.489%。不同信息流和计算开销未在同一时限配平，不能把 xyz 的单项差异归给注意力结构。

~~~bash
for arm in plain mlp; do
  for s in desk xyz; do
    python -B experiments/v3_learn_eval.py --root "$TUM" --scene "1_$s" --arm "$arm" \
      --checkpoint "$OUT/first/${arm}_11/model.pt" --track "$BASE/${s}_40/track.csv" \
      --eval-tokens 8192 --max-splits 256 --folder "$OUT/wide/1_${s}_${arm}_11"
  done
done
~~~

## 额外消融种子、恢复与复核

[种子 29 和 47 的训练记录](../results/v3/learn/train_ablations_paired/fit.csv)补齐七个消融组，每组均有 11、29、47 三个种子，共 21 个模型、8064 次优化器更新。相同种子的抽样位置与错误状态依训练步重放。去历史使用专门的当前视角教师，去未来不使用后续视角计算损失，因此不能以训练损失大小直接推断其真实地图排名。前面只含种子 11 的表保留原有范围。

阶段快照改为先写完逐步日志再发布最终模型。超过 384 步的训练默认单独保存第 384 步权重，其 planned_steps 字段保留预定总步数。这允许按训练步数匹配，同时保留完整训练结果。按 96 或 128 步自动保存的 resume.pt 还含优化器和历史损失。输入签名不一致时拒绝恢复。测试覆盖故意缺少查询文件与全部参考文件的传感器清单、丢跟行保留、尾部额外记录拒绝、超出分裂预算退回母点编辑，以及四个重叠高斯在有深度并列时的前后层局部合成与完整稠密渲染一致性。

~~~bash
jobs="no_history no_camera no_competition no_solve no_future wrong_visibility off"
python -B experiments/v3_learn_batch.py fit --scenes 3_long_office_household \
  --cache "$OUT/cache" --preflight "$OUT/capacity_audit.csv" --fit "$OUT/first" \
  --steps 384 --seeds 29 47 --jobs $jobs
python -B experiments/v3_learn_batch.py eval --root "$TUM" --track-root "$BASE" \
  --fit "$OUT/first" --output "$OUT/first_eval" --seeds 29 47 --jobs $jobs
python -B experiments/v3_learn_report.py --source "$OUT/first" \
  --target "$OUT/more_ablations" --label fit --seeds 29 47 --jobs $jobs
~~~

## 混合训练选样记录

[三序列清单](../results/v3/learn/mixed/windows.csv)按每个窗口记录输入的轨迹和位置摘要。fr2/xyz 首次离线评分遇到重复动捕时间戳，原进程没有留出完整轨迹文件。准备程序同时检查归档完成状态、完整 track.csv 和 metrics.csv，未读取失败目录。上游修复并复跑后，重新核实每个输入戳、失败分母、角色和缓存对应关系。fr2/desk 仅有 2169 个匹配到动捕的跟踪输入，训练没有借此筛选时刻。

| 训练侧轨迹 | 同步 RGB-D 对 | 排除查询后接受 / 尝试 | 三帧窗口 | 时间分散选中 | 缓存位置里的出生数 |
|---|---:|---:|---:|---:|---:|
| fr2/xyz | 3615 | 3525 / 3525 | 450 | 96 | 27578 |
| fr2/desk | 2893 | 2821 / 2821 | 360 | 96 | 75106 |
| fr3/long_office_household | 2488 | 2425 / 2426 | 309 | 96 | 78252 |

全部 1119 个窗口的三个索引均为 8 的倍数，严格按时间递增，排除了全部 39 加 40k 的查询。288 个选中窗口共 471744 个缓存位置。训练步再以相位抽取其中 204 个位置。混合训练的张量、权重和完整恢复状态保持本地。三段只按训练来源分别计数，不推定三个独立房间，也没有把同一空间的其他轨迹当作盲测。

混合运行中的训练按种子 11、29、47 和几何、普通、MLP 的顺序接续。阶段模型第 384 步保留与单一训练来源的同步数对照，最终目标 576 步。两个评测队列分别消费已完成的模型。可用训练启动器的退出标记配合评测器的 --follow-fit 让两项交叠，日志中对并发计时不作正式吞吐结论。

## 8192 token 再测两组种子

[大窗口三种子同口径回放](../results/v3/learn/wide_all/mean.csv) · [逐种子对照](../results/v3/learn/wide_all/paired.csv) · [相对 1024 token 的变化](../results/v3/learn/wide_all/delta_mean.csv)。完整表包含上面已报告过的种子 11，每次运行只计一次。

| 末图均值 | 几何 | 全注意力 | MLP |
|---|---:|---:|---:|
| desk 2 cm | 25.313 | 25.289 | 25.244 |
| desk 5 cm | 58.725 | 58.920 | 58.795 |
| desk 过近 | 16.045 | 15.943 | 16.038 |
| xyz 2 cm | 48.170 | 46.450 | 46.856 |
| xyz 5 cm | 77.318 | 77.879 | 77.567 |
| xyz 过近 | 9.124 | 8.692 | 8.860 |
| xyz 边缘 2 cm | 19.466 | 18.036 | 18.456 |
| xyz PSNR dB | 14.399 | 14.332 | 14.416 |

窗口放大后的 2 cm 变化在 desk 的三个模型各三个种子全负。xyz 的几何模型比原 1024 token 自身平均高 3.832 个百分点，但 PSNR 平均降低 0.341 dB。相同 8192 token 下，几何网络在 xyz 的 2 cm 比普通注意力平均高 1.720 个百分点，5 cm 和过近均更差，种子间不一致。

**反例为种子 29。** 几何模型在 xyz 仅 42.223%，同种子全注意力 47.883%，MLP 44.351%。98 次编辑共有 160524 个位置，该模型选择删除 86918 次，其中拒绝出生 42227 次。末图仅 130983 点，种子 11 则为 181185 点。这是强烈的动作分布差异。此处未单独固定删除选择，不能据此将全部几何变化归因为删除。各臂相同 token 数和每批最多 256 次分裂，实际注意力计算量及最终点数不同。

~~~bash
for seed in 11 29 47; do
  for arm in geo plain mlp; do
    for s in desk xyz; do
      dir="$OUT/wide/1_${s}_${arm}_${seed}"
      if [ -f "$dir/scores.csv" ]; then continue; fi
      python -B experiments/v3_learn_eval.py --root "$TUM" --scene "1_$s" --arm "$arm" \
        --checkpoint "$OUT/first/${arm}_${seed}/model.pt" --track "$BASE/${s}_40/track.csv" \
        --eval-tokens 8192 --max-splits 256 --folder "$dir"
    done
  done
done
python -B experiments/v3_learn_report.py --source "$OUT/wide" --target "$OUT/wide_all" \
  --jobs geo plain mlp --label token8192
python -B experiments/v3_learn_compare.py --inputs "$OUT/report" "$OUT/wide_all" \
  --target "$OUT/wide_all"
python -B experiments/v3_learn_delta.py --reference "$OUT/fr3_main" \
  --treatment "$OUT/wide_all" --output "$OUT/wide_all"
~~~

## 固定每次提议后量化单次真实干预

[825 次完整 CPU 光栅读出](../results/v3/learn/frozen_cpu/summary.csv) · [分种子分解](../results/v3/learn/frozen_cpu/effects_by_seed.csv) · [逐查询分解](../results/v3/learn/frozen_cpu/effects.csv)

在 14 个 desk 和 19 个 xyz 的查询前，取原始相邻轨和标准融合前缀最后一次写图，冻结同一份输入图与 204 个待编辑位置。每次从同一前缀分别写入 25 个克隆，包含原始和三个求解器、九个网络、几何模型各三个种子的四类反事实。跨时刻只推进原始前缀。每次网络只看历史窗口，不带先前编辑分支的隐状态。推断与评分使用 CPU FP32 网络与原 Tiled CPU 光栅，全部写图封存后才读取下一查询。对照先前 CUDA 的四个非学习分支，输入和候选摘要均为 132/132 一致。输出图仅 33/132 摘要完全相同，三种距离正确数均为 132/132 一致。这里保留数值差异，不作位级复现声明。

| 相对原始 2 cm 净正确射线 | 解析 | Adam-8 | LM | MLP | 全注意力 | 几何 |
|---|---:|---:|---:|---:|---:|---:|
| desk | +181 | +678 | +178 | +533.3 | +505.7 | +647.3 |
| xyz | −421 | −145 | −308 | +376.3 | +395.0 | +732.7 |

小数为三种子平均，分母为 desk 3208480 和 xyz 4416436 条有效参考深度射线。几何在两段的净值仅约 +0.020 和 +0.017 个百分点。相对普通注意力，两个场景都是两胜一负，不能从三种子均值判断稳定优势。几何模型两段过近射线分别多 148 和约 39 条。与原始融合相比，desk 的持续末图仍为负。

**条件分解。** 在几何模型已得出的同一提案上，连续分支撤回删除，将分裂换成母点连续更新；结构分支保留删除、分裂，置零连续增量与相机增量。以下均相对未编辑的同一前缀，交互项为完整效果减两项之和。相机条件贡献只去掉已定动作中的相机增量，不能再次与前三项相加。

| 2 cm 平均净值 | 完整 | 仅连续 | 仅结构 | 交互项 | 相机条件贡献 | 复核后 |
|---|---:|---:|---:|---:|---:|---:|
| desk | +647.3 | +506.7 | +119.0 | +21.7 | +130.3 | +604.3 |
| xyz | +732.7 | +757.0 | −85.0 | +60.7 | −31.7 | +315.0 |

xyz 单次结构变化的平均直接贡献为负，非加性交互为正。三种子的仅结构净值为 −21、−306、+72。相机分量同样可能反号。增加独立历史否决后，xyz 三种子的 2 cm 净值均减少。这些条件干预不能回答重新计算最优动作后的效果，也不能解释所有后继分歧。

~~~bash
args=()
for arm in geo plain mlp; do
  for seed in 11 29 47; do
    args+=(--checkpoint "${arm}_${seed}=$OUT/first/${arm}_${seed}/model.pt")
  done
done
for s in desk xyz; do
  python -B experiments/v3_learn_frozen.py both --device cpu --root "$TUM" \
    --scene "1_$s" --track "$BASE/${s}_40/track.csv" --folder "$OUT/frozen_cpu/$s" \
    "${args[@]}" --decompose geo_11 --decompose geo_29 --decompose geo_47
done
python -B experiments/v3_learn_effects.py --source "$OUT/frozen_cpu" --target "$OUT/frozen_report"
~~~

## 固定优化器步数复核训练来源

在混合三序列的第 384 步同步留存模型，与只用 fr3 的第 384 步逐种子、逐架构复核。这里使用种子 11 的三套模型，输入和查询时间与原来的两条开发轨完全相同。每次最多抽取一个窗口；单源在 fr3 抽 384 次，混合在三段各抽 128 次。比较的是训练分布连同每个来源被访问次数的改变。后续第 576 步直接成绩另列。

[同一步数回放](../results/v3/learn/matched/summary.csv)与[混合减单一来源](../results/v3/learn/matched/delta.csv)表明，3 个模型在 2 段上的 2 cm 均未超过各自单来源结果。desk 几何、普通、MLP 的变化为 −0.005、−0.164、−0.146 个百分点；xyz 为 −1.574、−0.147、−0.769 个百分点。xyz 几何的 10 cm 却增加 0.112 个百分点，过近降低 0.134 个百分点。这里没有据个别指标选择训练步数，也没有据一个种子认定增加来源有害。

~~~bash
for arm in geo plain mlp; do
  for s in desk xyz; do
    python -B experiments/v3_learn_eval.py --root "$TUM" --scene "1_$s" --arm "$arm" \
      --checkpoint "$OUT/mix/fit/${arm}_11/model_384.pt" --track "$BASE/${s}_40/track.csv" \
      --folder "$OUT/matched/1_${s}_${arm}_11"
  done
done
python -B experiments/v3_learn_report.py --source "$OUT/matched" --target "$OUT/matched_results" \
  --jobs geo plain mlp --seeds 11 --label matched384
python -B experiments/v3_learn_delta.py --reference "$OUT/fr3_main" \
  --treatment "$OUT/matched_results" --seeds 11 --output "$OUT/matched_results"
~~~

## 训练结果与断点完整性

[fr3 来源的 34 组](../results/v3/learn/ledger_fr3.csv)与[混合来源的 9 组](../results/v3/learn/mixed/ledger.csv)合计 43 个最终模型、18240 个优化器更新。模型摘要按参数名、形状、类型和实际张量字节计算，43 个摘要互不相同。逐一比对最终模型与恢复点中的全部权重、训练配置及记录，校验参数有限、AdamW 两个矩的形状和有限性、二阶矩非负及每个已激活状态的步数。均通过。训练阶段峰值是 PyTorch 分配的显存，计时来自并发任务，未包含完整实时建图。

fr3 组包括三架构三种子、七消融三种子、深度的另两次与展开长度的另两次。混合组再次训练三架构三种子，每组 576 步，每段各取 192 步。主对照的所有 83 组参数张量均有优化器状态。去历史的三个模型和一步展开的一个模型各少了 memory.weight 和 memory.bias 的优化器状态。去历史模型推断时本来就不消费旧状态。一步展开的评测接口则据此修正，独立检查同一深度两步展开时投影有梯度。该复核解释为什么仅看总参数量仍会遗漏不参与优化的参数。

~~~bash
python -B experiments/v3_learn_ledger.py --source "$OUT/first" "$OUT/d12" "$OUT/d24" \
  "$OUT/u1" "$OUT/u4" --output "$OUT/ledger_fr3.csv"
python -B experiments/v3_learn_ledger.py --source "$OUT/mix/fit" \
  --output "$OUT/ledger_mixed.csv"
~~~

## 修复后用相同历史接口复测

[关闭跨帧隐藏状态的回放](../results/v3/learn/memory/summary.csv)统一保留前一张建图帧的真实观测，禁用每次更新之间的隐向量。使用原有种子 11 的固定权重，无须更换模型或重训。下表的 first 对应原两步网络。一步组默认已按训练资格采用该路径，另外两组用于核验推断接口敏感性。

| 训练展开 | desk 2 cm | desk PSNR | xyz 2 cm | xyz PSNR |
|---|---:|---:|---:|---:|
| 1 步 u1 | 26.849 | 12.338 | 45.051 | 14.722 |
| 2 步 first | 26.668 | 12.356 | 45.222 | 14.741 |
| 4 步 u4 | 26.701 | 12.357 | 44.649 | 14.741 |

相对[一步组首次失配记录](../results/v3/learn/u1/summary.csv)，修正后的 2 cm 在 desk 增加 0.120 个百分点，在 xyz 降低 0.130 个百分点。与有效的[两步原回放](../results/v3/learn/fr3_main/summary.csv)相比，关闭隐藏状态后两段分别提高 0.068 和 0.168 个百分点。现阶段同一观测内训练的递归记忆并未证明可直接跨建图帧迁移。恢复旧接口仅用于复现已记录的异常。

~~~bash
for u in u1 first u4; do
  for s in desk xyz; do
    python -B experiments/v3_learn_eval.py --root "$TUM" --scene "1_$s" --arm geo \
      --memory off --checkpoint "$OUT/$u/geo_11/model.pt" --track "$BASE/${s}_40/track.csv" \
      --folder "$OUT/memory/1_${s}_${u}_11"
  done
done
python -B experiments/v3_learn_report.py --source "$OUT/memory" \
  --target "$OUT/memory_report" --label memory_off --jobs u1 first u4 --seeds 11
~~~

## 三段混合训练后的实测

[逐段均值与强基线](../results/v3/learn/mixed/mean.csv) · [每个种子和时刻](../results/v3/learn/mixed/summary.csv) · [同种子差值](../results/v3/learn/mixed/paired.csv) · [相对原来单训练来源的变化](../results/v3/learn/mixed/delta_mean.csv) · [逐写入](../results/v3/learn/mixed/events.csv) · [训练曲线](../results/v3/learn/mixed/curves.csv)

9 次混合训练都完成 576 步。36 次闭环更新使用同一相邻 RGB-D 跟踪输入，按 40 对留出，8 对写图，首帧外 204 个编辑位置，保持每次最多 256 次分裂和 3072 个融合出生的约束。相机增量按当前观测权重作用于接受编辑的高斯，不传给后续跟踪。地图反馈只作用于后续写图与编辑。使用原始 Tiled 全图首帧系查询，按同一有效分母核验。保留 3762 个预定写入和 1458 次查询读出。每条轨每个种子独立计算后取算术均值。下表前三列为末图 2 cm 正确率，后五列为几何模型其余指标。

| fr1 | MLP | 全注意力 | 几何 | 5 cm | 10 cm | 过近 | 命中 L1 cm | PSNR dB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| desk | 26.786 | 26.723 | 26.720 | 59.780 | 79.875 | 15.448 | 9.406 | 12.336 |
| xyz | 43.737 | 43.726 | 43.325 | 76.770 | 86.049 | 9.665 | 7.753 | 14.725 |
| desk2 | 20.135 | 20.091 | 20.094 | 43.914 | 66.679 | 21.641 | 15.044 | 11.066 |
| room | 9.035 | 8.662 | 8.872 | 20.015 | 30.205 | 49.997 | 44.379 | 9.317 |

混合训练后，几何模型末图 2 cm 在四段上的均值均低于同参数 MLP。配对的 4 段 × 3 个种子中，高于 MLP 4 次、高于全注意力 5 次、高于 Adam-8 8 次、高于 LM 7 次、高于原始融合 6 次。几何相对 MLP 在边缘 2 cm 有 9 次更好。几何相对原始融合的 PSNR 仅高出 1 次。多段来自同一物理空间，大量观测相关；这些次数用于显示方向，不作独立样本显著性判断。

几何模型 241740 个拟议位置中保持 1928 次、只改连续参数 131996 次、删除或拒绝出生 25621 次、分裂 82195 次。全注意力与 MLP 分别分裂 100827 和 120205 次，均无保持。所有模型的传播请求仍为零。几何模型初步学会少量拒绝，但这一变化没有解决精细几何与颜色的冲突。相较只用 fr3 的 384 步，混合 576 步的几何 xyz 2 cm 三种子均降低，均值低 1.013 个百分点。训练来源和优化器步数都有变化，应结合上面第 384 步对照解释。

~~~bash
python -B experiments/v3_learn_batch.py eval --fit "$OUT/mix/fit" \
  --root "$TUM" --track-root "$BASE" --dev desk xyz desk2 room --output "$OUT/mix/eval"
python -B experiments/v3_learn_report.py --source "$OUT/mix/eval" --target "$OUT/mix/results" \
  --label mixed --jobs geo plain mlp --dev desk xyz desk2 room
python -B experiments/v3_learn_compare.py --inputs "$OUT/report" "$OUT/extended_controls" \
  "$OUT/mix/results" --target "$OUT/mix/results"
python -B experiments/v3_learn_delta.py --reference "$OUT/fr3_main" "$OUT/fr3_extended" \
  --treatment "$OUT/mix/results" --output "$OUT/mix/results"
~~~

## 七项消融的完整三种子回放

[新增种子 29、47 的持续评测](../results/v3/learn/fr3_ablations_paired/summary.csv)与前述种子 11 共同构成 7 个干预 × 3 个种子 × 2 段，共 42 次回放、1386 行评分。表中为[各消融减完整几何模型的配对差](../results/v3/learn/fr3_ablations_paired/delta_mean.csv)，单位为末图 2 cm 正确率百分点，正数表示去掉该项或错配后更好。最右列计 xyz 中该差为正的种子数。

| 干预 | desk | xyz | xyz 改善种子数 |
|---|---:|---:|---:|
| 去历史 | −0.038 | +0.496 | 3/3 |
| 去相机 | −0.003 | +0.152 | 2/3 |
| 去结构竞争 | −0.068 | −0.013 | 1/3 |
| 去共享消元 | −0.003 | −0.225 | 1/3 |
| 去未来监督 | −0.109 | +0.288 | 2/3 |
| 错配可见性 | −0.049 | +0.372 | 3/3 |
| 关闭注意力消息 | −0.025 | −0.380 | 1/3 |

在 xyz 上，错配可见性和去历史的 2 cm 三种子都高于完整模型。去历史同时使 10 cm 下降 0.114 个百分点，过近上升 0.150 个百分点，颜色降低 0.009 dB。去共享消元使 xyz 的 2 cm 均值降低，却使 5 cm 提高 0.104 个百分点。去结构竞争使 desk 的 2 cm 在三个种子均回退，xyz 则只有很小的平均差别。这批消融没有给出稳定的跨场景独立收益，尤其不能用一个种子的正差证明某种消息一定有用。

~~~bash
jobs="no_history no_camera no_competition no_solve no_future wrong_visibility off"
python -B experiments/v3_learn_report.py --source "$OUT/first_eval" \
  --target "$OUT/ablation11" --label fr3 --seeds 11 --jobs $jobs
python -B experiments/v3_learn_report.py --source "$OUT/first_eval" \
  --target "$OUT/ablation2947" --label fr3 --seeds 29 47 --jobs $jobs
python -B experiments/v3_learn_delta.py --reference "$OUT/fr3_main" \
  --treatment "$OUT/ablation11" "$OUT/ablation2947" --base geo --output "$OUT/ablation2947"
~~~
