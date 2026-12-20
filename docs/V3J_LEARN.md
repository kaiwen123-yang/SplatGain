# v3j 同一次融合后，学习能否改善等量编辑

2026-12-20 北京时间 · [研究规划](IROS_SYSTEM.md) · [v3i 先前实验](V3I_LEARN.md)

## 比较问题

把一次融合后最值得改动的位置和动作交给大型 Transformer 选择。每种新策略都从 204 个真实高斯里选 64 个编辑，允许动作由相同的历史记录决定。第一轮冻结 33 张 TUM 前缀地图，严格匹配动作候选，重新写图并重排后视射线。第二轮从空图持续写入，早期行动会改变后续匹配。后者固定传感器、轨迹、选点算法和编辑次数，不能保证干预后两张图还具有相同 ID 和历史。

TUM 只检验学习机制与写入后果。此处的「直接」是相同机会下的强解析规则。普通投影匹配加均值融合称为 seed。v3i 采用原模型、原编辑数、原分裂与延迟策略，两者都用作历史参照。走廊整圈隔离与 GOFusion 的外部基线由主实验单独评估，本页没有使用走廊图像或 GOFusion 的输出。

## 输入、编辑及直接规则

[前缀复原](../experiments/v3j_learn_prefix.py) · [desk](../results/v3j/learn/prefix_desk.csv) · [xyz](../results/v3j/learn/prefix_xyz.csv) · [动作及分配](../src/splatgain/v3j_learn.py)

fr1/desk 与 xyz 各 14、19 个窗口。由传感器空图重放核对完整地图指纹、候选 ID、19 个高斯参数、来源次数和匹配前状态。两段共 2,928 个可逆候选事件。沿用 v3i 对最近来源施加 0、15、40 mm 受控位姿修订，每档共享同一高斯参数、两视角和冻结射线栅格。训练与评估的修订机制相同。扰动局限在候选中的可逆点，不代表全局位姿图的真实传播。

每个位置比较四个动作。未入选的位置保留普通融合。

1. 恢复最近来源匹配前的中心和颜色，贡献计数减一。缺少有效快照时禁止。真实写入重新查 ID，核对逆操作并写回原快照。若仅属性没变但减少了一次贡献，仍计为撤销。
2. 收窄两个切向尺度，对数标准差减 0.34，不透明度 logit 减 2。
3. 扩展两个切向尺度，对数标准差加 0.34，不透明度 logit 加 1。
4. 对当前和旧视角投影周围的 2×2 像素，在 5 cm 内按像素距离和深度差重新加权。保持原点一份先验权重，沿真实相机射线更新中心和颜色，旧视角权重乘 0.5。重拟合没有实际改变时禁止。

直接组在原有前后景上，逐个动作计算合成前后代价差。沿用 v3i 的深度截断、错误过近、覆盖和颜色代价。将当前与历史视角按 1 与 0.5 加权，忽略没有有效深度的视角。每个 ID 取最优合法动作，按分数选前 64 个，平分按原始次序处理。另列两个视角同时有效时扣去一半收益分歧的 consensus、禁止逆操作的 direct_no_undo、只在扩展中选优的 expand。严格相等的配额可能强制选择低收益行动。四种动作均不分裂、不新增、不删除高斯，后续新增点仍取决于真实匹配。

## 第一轮预测和中间分配

[训练输入](../experiments/v3j_learn_data.py) · [训练](../experiments/v3j_learn_train.py) · [模型摘要](../results/v3j/learn/models.csv) · [训练损失](../results/v3j/learn/training.csv) · [封存程序](../experiments/v3j_learn_infer.py) · [决策摘要](../results/v3j/learn/decisions.csv)

fr2/xyz、fr2/desk、fr3/long_office_household 各 96 个注册窗口，每个窗口三种扰动。模型输入由传感器包和来源构造。第 1、2、4 个后续传感器关键帧仅供评估训练动作，缺失时不计。全部 864 条记录各训练一次，18 个模型共 15,552 步。每个模型 42,803,016 参数，204 个位置 token，宽度 768，6 层，12 头。种子 11、29、47。联合组以两视角直接收益经过反双曲正弦压缩后的 0.3 倍为初值。第一阶段和末层学习后视收益，同时惩罚选错动作、漏掉有价值的位置和有害行动。

设每个位置合法动作的预测值为 $s_{ia}$。前三层后计算 $m_i=\log\sum_a\exp(s_{ia})$，用二分寻找公共价格 $b$，使 $\sum_i\sigma(m_i-b)=64$。各动作的软分配为 $\pi_{ia}=\sigma(m_i-b)\operatorname{softmax}_a(s_{ia})$。反向传播包含公共价格对其他位置变化的响应。每个位置接收自身的分配、近邻加权分配、总需求和边际差。近邻按投影像素距离和深度差衰减。最后三层重新估值，再按与直接组相同的规则做离散编辑。20 轮二分只约束中间期望值，写入器另查精确的 64 个 ID。

- independent 重新训练并屏蔽中间分配，保留直接初值和全局注意力。disable_exchange 在同一联合权重上屏蔽中间分配。disable_undo 只禁撤销，允许释放的位置由其他行动补齐。
- plain 同时去掉分配和直接初值，仍能看到原始观测及动作证据。mlp 使用等参数的门控 MLP 并汇聚全局均值。no_witness 屏蔽旧视角的显式见证，历史已在共同的重拟合候选中生效。
- myopic 使用当前与历史两视角的即时直接收益监督。没有后视的候选不进入其他组的后视监督。全部组共享动作和可逆权限，禁止逆操作的例外单列。

## 固定输入的后视结果

[实际硬写入](../experiments/v3j_learn_hard.py) · [审计](../experiments/v3j_learn_hard_report.py) · [逐窗口](../results/v3j/learn/hard_detail.csv) · [场景和种子](../results/v3j/learn/hard_cells.csv) · [等权汇总](../results/v3j/learn/hard_macro.csv)

封存 28 组决策后才打开后视。每次在同一修订后的完整地图上编辑，按固定后视中心重选近 16 个高斯并重新排序、合成。3,069 组写入中，297 组原始 v3i 的动作和已发布累计读数逐项吻合至 $10^{-7}$。代理收益按有见证的位置平均，再等权平均场景和种子。深度为预乘深度除以不透明度，命中要求不透明度超过 0.01。10 cm 正确率包括漏面。相邻位置可重复同一像素，此处只报告局部后视。

从 0 到 40 mm 三档，联合局部命中 MAE 依次 142.362、142.354、142.237 mm，直接规则 142.463、142.397、142.189 mm，原 v3i 为 142.956、142.936、142.611 mm。与直接规则比较，联合在三档分别有 6/6、4/6、1/6 个场景和种子配对降低深度误差。三档平均 10 cm 正确率均略低。MLP 和同权重关闭分配三档的平均局部 MAE 均优于联合。

尤其是 40 mm 档，联合三种子合计只撤销 44 次，直接规则单次运行 267 次。第一轮联合的代理收益分别为 1.2466、1.1696、1.0278，直接规则为 1.2276、1.1717、1.1031。对有时显著受益、有时伤害较大的来源，压缩均值和动作风险的共同监督可能低估罕见大收益。这是下一组的动机。

## 追加探索，预测每个动作的收益分布

[离散分布](../src/splatgain/v3j_learn_distribution.py) · [重建监督](../experiments/v3j_learn_dist_data.py) · [训练与校准](../experiments/v3j_learn_dist_train.py) · [封存](../experiments/v3j_learn_dist_infer.py) · [比例选择](../results/v3j/learn/exploratory/calibration.csv) · [决策](../results/v3j/learn/exploratory/decisions.csv)

在看过上述开发结果后增加这一组。保持动作和合法性不变。每个有效后视的代价差线性分摊在相邻的两个档位，21 个档位覆盖 ±128 代理毫米。截断后的一阶矩保持不变。用中层和末层的对数损失、沿非均匀收益区间积分的累积分布平方差、预测期望误差训练。中层的预测期望进入相同的可微配额分配，末层预测分布的期望用于选择实际行动。

fr2 两段的 576 个样本训练两轮，fr3 的 288 个样本单独选择混合比例。9 个 42,926,056 参数模型，共 10,368 步。每个模型在 0、0.25、0.5、0.75、1 五种网络权重下，按冻结其他贡献时所选动作的后视收益评分。每类结构按三种子平均选择比例，联合、普通 Transformer 和 MLP 均选 75% 网络与 25% 直接规则。三个比例在打开本轮 fr1 输入前写入文件。分布组和第一轮的训练场景和步数不同，两者差值不能单独归因于分布损失。

[逐窗口](../results/v3j/learn/exploratory/hard_detail.csv) · [场景和种子](../results/v3j/learn/exploratory/hard_cells.csv) · [等权汇总](../results/v3j/learn/exploratory/hard_macro.csv)

2,772 次后视复评中，纯直接分支相对第一轮逐张量决策、逐行指标都相同。校准联合三档代理收益 1.2590、1.2014、1.1185，MLP 为 1.2231、1.1528、1.0754，普通 Transformer 为 1.2595、1.2005、1.1175。平均代理量三档都高于直接规则，分场景看只有 desk 三档平均均受益，xyz 三档平均均退化。纯网络只有 0 mm 档平均代理量胜直接规则。关闭分配后 40 mm 代理量反而从 1.1185 升至 1.1201。

40 mm 档校准联合共撤销 333 次，命中 MAE 142.248 mm，禁止撤销时 142.209 mm，直接规则 142.189 mm。联合三档 10 cm 正确率仍低于直接组。观察到了代理量与实际深度判断不同的情形。

## 交叉写图，区分改动作与改位置

[交叉脚本](../experiments/v3j_learn_cross.py) · [1,188 个新增分支](../results/v3j/learn/cross_detail.csv) · [分场景种子](../results/v3j/learn/cross_cells.csv) · [贡献分解](../results/v3j/learn/cross_macro.csv)

对每个固定前缀，直接组与联合组各选 64 个高斯。保留两组原结果 $D,L$。交叉组 $A$ 保持直接组 64 个 ID，只在双方都选中的位置替换成网络动作。交叉组 $B$ 保留共同位置的直接动作，将剩余位置整组替换成网络独有的 ID 和相应动作。独有位置可能有不同动作，因此 $B$ 同时检验位置和这些位置的关联动作。两组均实际写入完整地图、核对来源逆操作、重排及重新合成。后视只用于评分。

令 $U$ 为收益方向统一后的分数，深度 MAE 取负。共同位置的动作贡献取 $[(U_A-U_D)+(U_L-U_B)]/2$，独占位置整体贡献取 $[(U_B-U_D)+(U_L-U_A)]/2$，两者之和严格还原 $U_L-U_D$。交互项为 $U_L-U_A-U_B+U_D$。汇总文件的 shared 和 exclusive 是两种替换顺序的平均贡献。如果要看只执行其中一步的实际分支，各项减去一半的交互项。

**关键诊断**是第一轮保留直接组 ID 后只换共同位置的动作，三档实际局部命中深度比直接组改善 0.0325、0.0307、0.0234 mm，PSNR 增加 0.00149、0.00180、0.00294 dB。10 cm 正确率变化 +0.0068、+0.0052、−0.0068 个百分点。只更换独占位置及其动作时，18 个场景和种子配对中没有一对提高 10 cm 正确率，也没有一对提高 PSNR。三档交叉试验共享同一批前缀，不能视作 18 个独立试验。40 mm 时共同位置动作的深度贡献 +0.0233 mm，独占位置贡献 −0.0711 mm，合计 −0.0479 mm。

校准分布组在 40 mm 时的代理量优势也主要来自共同位置换动作，贡献 +0.0142，独占位置 +0.0012 代理毫米。两个分量的深度贡献却分别是 −0.0212、−0.0375 mm。只调整排序很难解决此处的评估目标差异。

## 从空图持续写入和两种末图读出

[主组写入](../experiments/v3j_learn_stream.py) · [探索组写入](../experiments/v3j_learn_dist_stream.py) · [核验程序](../experiments/v3j_learn_stream_report.py) · [按段和种子](../results/v3j/learn/stream_detail.csv) · [等权均值](../results/v3j/learn/stream_macro.csv) · [配对增减](../results/v3j/learn/stream_pairs.csv)

在 fr1/desk、xyz、desk2、room 上直接使用原传感器和 v3h 固定跟踪结果，取消受控位姿扰动。沿用 SeedMap 的匹配和采样逻辑，首次成图后每个传感器关键帧最多新建 3,072 个高斯。每次真实融合记录最近来源的中心与颜色，后续如有重拟合导致这两项与快照不一致，该逆操作失效。只调整支撑范围和不透明度不改动中心或颜色，因此保留逆操作。恢复后清除对应权限，之后的新匹配可重新记录。每次决策统计直接规则在**当前分支地图**会选择的动作。直接规则自有的整条轨迹另从空图开始。所有方法均在完成最后一次写入后才使用参考查询姿态和像素。

局部后视的读数使用归一化深度。整图沿用 v3i 的 Tiled 渲染器，按累计不透明度首次达到 0.5 处的深度评分。两条投影都保留高斯中心和深度排序。限幅版本仅在计算协方差时限制视锥外的投影雅可比。深度误差按本方法命中像素计算，漏面单列。10 cm 正确率以所有有效参考像素为分母，颜色按整图计算。比较不同种子时直接组只建一次，重复作为配对参考。三个种子共享同一批视角，不能当作三个独立场地。

主组与直接规则在原始投影下的 MAE 为 18.3680、18.5609 cm，限幅时为 17.1704、17.1671 cm。原始投影下 12 对场景种子只有 6 对深度更好，限幅后为 4 对。原始和限幅各只有 3 对同时降低深度误差、提高 10 cm 正确率和 PSNR。普通融合为 18.4739、17.1523 cm，v3i 为 18.5061、17.1528 cm。关闭中间分配保留原联合权重得到 18.3676、17.1701 cm，两个读数都略好于启用时。

[敏感性定位](../experiments/v3j_learn_sensitivity.py)及[按场景和种子的贡献](../results/v3j/learn/sensitivity.csv)保留全部查询。对每种方法、每种读出，单帧贡献取该帧绝对误差之和除以该段该方法的命中总数。先求直接减网络，再求原始减限幅。各帧之和严格还原该段的改善差异。room 里三个种子的原始投影改善为 +15.832、−44.178、+51.217 mm，限幅后为 −0.246、−0.417、−0.045 mm。绝对贡献最高的查询依次是帧 879、39、879，占全段绝对贡献之和的 60.28%、44.52%、57.99%。房间外三段原始投影平均改善仅约 0.03 mm。这些帧解释为何平均值敏感，未确定由哪个具体的高斯来源引起。

分布探索组使用 fr3 校准后固定的混合权重。在两种投影下，MAE 分别为 18.5307 和 17.1591 cm，相对同预算直接规则下降 0.302 和 0.080 mm。两种投影各有 6/12 个配对改善，10 cm 正确率平均各低 0.087 和 0.023 个百分点，PSNR 各低约 0.003 和 0.002 dB。此组在两种投影下的 MAE 都高于普通融合和原 v3i。第一轮 MLP 则为 18.0603、17.1580 cm，两个读数都比第一轮联合更低。

这一批共 136 张新末图、16 张历史锚点，按两种投影核对 6,156 个查询读数。四段每个种子合计 25,280 次等额编辑。新增组采用 GPU 网络推断，原 v3i 是历史 CPU 推断。评分统一用 CPU FP64 Tiled。编辑数一致不能推断计算量、显存、用时或端侧能耗一致。

## 最后一次探索，固定当前直接组所选的位置

[共同位置持续写入](../experiments/v3j_learn_shared.py) · [独立汇总程序](../experiments/v3j_learn_shared_report.py) · [12 张图逐图数据](../results/v3j/learn/shared_detail.csv) · [单列配对结果](../results/v3j/learn/shared_pairs.csv)

得知交叉组 $A$ 在固定前缀上三档局部深度与 PSNR 同时改善后，再对四段、三种子从空图持续实施该策略。每帧按本分支当前地图重新计算两种选择，严格保留本次解析规则选出的 64 个 ID。只在双方共同选中且动作不同时，改用第一轮联合权重的动作。12 张地图共 75,840 个编辑，两种规则共同选择 58,893 个位置，实际替换 1,855 个动作，占全部编辑的 2.45%。有 268 次实际来源撤销。12 张末图的 486 个读数与前一批分列。

**局部改善未延续到整图。** 原始和限幅 MAE 为 18.8852、17.1756 cm，分别比直接组高 3.244、0.084 mm。两种投影的 10 cm 正确率为 65.8398%、66.2133%，直接组为 65.9689%、66.2135%。在每种读出下，都只有 1/12 的场景种子配对同时提高深度、10 cm 正确率和 PSNR。

v3j 证实网络能改变实际分配与动作，也暴露出两个限制。第一，当前可见射线的条件代价受到覆盖、颜色和截断项影响，改善代理量无法保证改善第一命中深度。第二，在冻结的相邻关键帧上选择动作，没有计入该动作改变后续关联、重新采样和遮挡的完整影响。若继续研究，应在训练场景上以相同输入分支重放多次更新，按后续完整视图共同评估命中、尾部、漏面与颜色，先核对多步收益是否真的改变所选位置和动作。这个方向仍是待检验的假设。

## 复现顺序

在仓库根目录使用与 v3i 相同的 Python、PyTorch、OpenCV、SciPy 和 C++ 编译器。工作机使用 PyTorch 2.8.0+cu128。私有输入包含三段训练 cache 与 sources、四段传感器 data 与 tracks、dev.pt、dev_state.pt、v3h_maps 的普通融合和 v3i 下原 decisions、maps。公开的 v3i 摘要位于 results/v3i/learn。保留上次产物，改变模型或输入时使用全新工作目录。以下按阶段顺序列出命令，同阶段不同场景、模型或槽可以各在独立 tmux 会话运行，每个进程限单线程。相邻阶段以所有前置输出完整且命令正常退出为条件。

```bash
export CODEX_HOOK=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1
for s in desk xyz; do
    python -m experiments.v3j_learn_prefix --scene "$s"
done
for s in 2_xyz 2_desk 3_long_office_household; do
    python -m experiments.v3j_learn_data --scene "$s"
done
for arm in joint independent plain mlp no_witness myopic; do
    bash experiments/v3j_learn_queue.sh "$arm"
done
python -m experiments.v3j_learn_infer
for mm in 0 15 40; do
    for s in desk xyz; do
        python -m experiments.v3j_learn_hard --mm "$mm" --scene "$s"
    done
done
python -m experiments.v3j_learn_hard_report

for s in 2_xyz 2_desk 3_long_office_household; do
    python -m experiments.v3j_learn_dist_data --scene "$s"
done
for arm in distribution dist_plain dist_mlp; do
    for seed in 11 29 47; do
        python -m experiments.v3j_learn_dist_train --arm "$arm" --seed "$seed"
    done
done
python -m experiments.v3j_learn_dist_infer
for mm in 0 15 40; do
    for s in desk xyz; do
        python -m experiments.v3j_learn_hard --exploratory --mm "$mm" --scene "$s"
    done
done
python -m experiments.v3j_learn_hard_report --exploratory

for i in {0..8}; do
    python -m experiments.v3j_learn_stream --slot "$i" --slots 9
done
for seed in 11 29 47; do
    python -m experiments.v3j_learn_dist_stream --seed "$seed"
done
python -m experiments.v3j_learn_stream_report
python -m experiments.v3j_learn_sensitivity
for mm in 0 15 40; do
    python -m experiments.v3j_learn_cross --mm "$mm"
done
python -m experiments.v3j_learn_cross
for i in {0..3}; do
    python -m experiments.v3j_learn_shared --slot "$i"
done
python -m experiments.v3j_learn_shared_report
python -m unittest discover -s tests -p 'test_v3j_learn*.py' -v
```
