# 延迟收益、结构编辑与持久身份

[唯一规划](IROS_SYSTEM.md) · [第一阶段](V3_LEARN.md) · [传感器前缀清单](../results/v3b/learn/windows.csv) · [预检](../results/v3b/learn/preflight.csv) · [18 次训练](../results/v3b/learn/training.csv) · [逐段训练记录](../results/v3b/learn/curves.csv)

## 数据与输入边界

沿用第一阶段三个混合训练序列。fr2/xyz、fr2/desk、fr3/long_office_household 各取原来登记的 96 个窗口。用自主轨迹逐次重新融合，在原始永久行号未发生删除的 SeedMap 上核实高斯参数逐元素一致，再固定每窗 204 个位置，共 58752 个。留出 39 加 40k 的传感器对，所有监督均来自余下的建图观测。网络调用只接收当前高斯、候选身份、融合支持、当前与上一建图视角。已核实带有 future 键的包会被拒绝。

每窗训练后见证据取后续第 1、2、4 个已接受建图帧。首个时距有 288 个窗口，另两档各有 285 个。缺失见证不参与该项损失。先前的两个 Adam-8 教师分别使用当前加上一视角和仅当前视角。fr1 全部留作开发评估，查询图与参考位姿在正式地图封存后才打开。输入重建和无参考窗不访问最终确认空间。

## 可检验的更新

以原版全开的试融合为保持动作。其余选择为更新 13 维高斯参数、删除或拒绝出生、分裂。取候选点局部 2×2 射线，沿用冻结前后贡献的可微条件光栅。令 α 为积累不透明度，e 为归一化深度减传感器深度，模型比较的局部代价为

$$
c=\alpha\{\min(|e|,0.25)+0.25\min([{-e-0.1}]_+,0.15)\}
+0.1(1-\alpha)+0.04\operatorname{mean}|I-I_{obs}|.
$$

有效深度上的代价取平均，乘 1000 得毫米等价量。它包含未覆盖、外观与过近代价，和全图渲染的命中深度 L1 分开记录。对固定前缀，每种动作 j 的见证收益为保持代价减动作代价，记作 bⱼ。旧版的共享相机消元仍在网络内求解。分别预测只调旧点和同时应用相机增量时的连续与分裂收益，删除不受候选自身位置影响，合计五列。整帧相机收益按有效候选的连续编辑收益差取均值。只有预测为正时才让相机修正进入选中点，绝不直接传给后继跟踪。

训练同时预测三类量。第一项是后续可见视角的平均 bⱼ，第二项是在下一个独立观测确认后才写入的剩余收益，第三项是后两档平均收益负部。延迟分支要求下一帧 bⱼ 严格超过动作代价，成立时目标为剩余平均收益减动作代价后乘 2/3。立即写入的保守分数为第一项减动作代价及四分之一的第三项。延迟另扣 0.1。连续、删除和分裂的代价分别为 0.1、0.8、0.5 毫米等价量。该组数值为开发假设。状态间收益按 asinh 变换后做平滑 L1，另加共享相机收益校准、教师位移蒸馏与后续图像直接损失。每个候选与其他候选同时操作产生的非加性由全图重放检查。

现有点的直接删除要求当前和历史两视角都支持，出生可直接拒绝。暂缓保留普通融合结果。DelayBuffer 在下一次有效建图帧融合前，重新查找永久 ID，核实际参数和几何版本。历史锚修订、点消失和参数冲突导致旧提案失效。撤回分裂时同时退役新子点并恢复父点。已经永久删除的行不会仅凭复用的数组下标复活。复核只取一批历史，未知或未确认的尾部单列。当前与延迟提交共用每次 16 次分裂额度，超额立即分裂退为母点连续编辑。正式读出还要对相同地图同时比较原始和限幅投影。

## 真实训练

三种子 11、29、47。geo 为几何稀疏邻接，plain 为普通全注意力，mlp 为池化感知机。各自从同架构、同种子的第一阶段混合第 576 步模型开始。no_history、wrong_visibility、short 均从同种子的几何模型继续训练，分别关闭新阶段的历史输入并改用单帧教师、错配合成权重、只用下一时距。去历史不能抹掉初始化权重中过去学习的知识。沿用六层宽 768，1024 token，新增收益头后均为 43219890 参数，不传递没有在此训练过程中展开的隐状态。AdamW 编码器学习率 0.00001，收益头 0.0008。逐步轮转来源，每个已登记窗口访问一次，每 96 步保存模型、优化器与日志。18 套分别训练 288 步，共 5184 步。预检恢复后下一步损失差 0。并发实训测得最大 PyTorch 分配 1159048192 字节，单次计时不作正式时延结论。

几何模型三种子训练首、尾各 32 步的平均损失为 1.076 和 1.108。最后 32 步平均每次要求分裂 22.6 个、等待 33.8 个。这些训练窗口不同，也未形成收敛证明。只有对后续真实观测和独立提交地图的比较才能判断价值。

~~~bash
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for s in 2_xyz 2_desk 3_long_office_household; do
  python -B experiments/v3b_learn_cache.py --root "$TUM" --scene "$s" \
    --track-root "$BASE" --cache "$OLD/cache" --output "$OUT/cache"
done
python -B experiments/v3b_learn_train.py preflight --folder "$OUT/probe" \
  --root "$TUM" --track-root "$BASE" --cache "$OUT/cache" --pretrained "$OLD/mix/fit"
for seed in 11 29 47; do
  for arm in geo plain mlp no_history wrong_visibility short; do
    python -B experiments/v3b_learn_train.py fit --arm "$arm" --seed "$seed" \
      --cache "$OUT/cache" --pretrained "$OLD/mix/fit" --folder "$OUT/fit/${arm}_$seed"
  done
done
python -B experiments/v3b_learn_report.py fit --source "$OUT/fit" --output "$OUT/fit_report"
python -B -m unittest discover -s tests -p 'test_v3b_learn.py' -v
~~~

## 连续写图的强控制

[控制组主表](../results/v3b/learn/control/mean.csv) · [每个时刻](../results/v3b/learn/control/events.csv) · [每次读出](../results/v3b/learn/control/scores.csv)。本线固定 C0 自主相邻跟踪的留出轨，第一帧建立地图，之后只读已到达建图帧。seed 保持原融合。analytic 是共享相机消元与有界梯度，adam 为 8 步投影 Adam，lm 为一次阻尼 Gauss-Newton。三个求解器的结构编辑均接相同的下一次有效观测撤回检查。求解器不预测等待，保留对所有实际改点和分裂的复查权。每个初次操作后，后续关联及候选随地图重新形成。

以下为限幅雅可比的终态，按全部有效深度累计。共同命中差为仅在当前臂和 seed 同时命中的像素上重算的 L1 差，负数有利。原始投影同时保留。8 个控制运行共 684 次写图时刻、264 行评分，计时来自并发开发，不作等时比较。

| 轨迹 | 方法 | 命中 L1 cm | 共同命中差 cm | 2 cm % | 过近 % | 漏面 % | PSNR dB |
|---|---|---:|---:|---:|---:|---:|---:|
| desk | seed | 9.3661 | 0 | 27.014 | 15.333 | 1.458 | 12.335 |
| desk | analytic | 9.3731 | +0.0041 | 27.143 | 15.306 | 1.449 | 12.333 |
| desk | adam | 9.3834 | +0.0145 | 27.027 | 15.406 | 1.438 | 12.318 |
| desk | lm | 9.3587 | −0.0069 | 27.017 | 15.331 | 1.445 | 12.326 |
| xyz | seed | 7.8294 | 0 | 42.828 | 9.939 | 1.189 | 14.742 |
| xyz | analytic | 7.7718 | −0.0568 | 41.951 | 9.627 | 1.184 | 14.728 |
| xyz | adam | 7.7711 | −0.0614 | 42.954 | 9.675 | 1.171 | 14.722 |
| xyz | lm | 7.7950 | −0.0340 | 42.046 | 9.661 | 1.179 | 14.729 |

desk 上仅 LM 降低命中 L1，2 cm 变化只有 +0.003 个百分点。xyz 上三条强控制均降低命中 L1，解析和 LM 的 2 cm 却下降。保留原始和限幅读出，不用其中较有利的一项替代另一项。以上为地图编辑对照；历史锚修订和实际发布由独立联合系统测量。

~~~bash
for s in desk xyz; do
  for m in seed analytic adam lm; do
    python -B experiments/v3b_learn_run.py --root "$TUM" --scene "1_$s" \
      --track "$BASE/${s}_40/track.csv" --arm "$m" --reference "$OUT/live/1_${s}_seed_0_full" \
      --folder "$OUT/live/1_${s}_${m}_0_full"
  done
done
python -B experiments/v3b_learn_report.py live --source "$OUT/live" \
  --output "$OUT/control" --methods seed analytic adam lm --seeds 11
~~~

## 共享相机校准

[每次训练外预测](../results/v3b/learn/forecast.csv)与[逐种子误差](../results/v3b/learn/camera.csv)使用封存候选。对于连续参数，比较相同增量是否附带一份共享相机修正。对每个窗口，以其后第 1、2、4 个合法建图时刻的有效预测收益差为目标，不打开查询标签。这里的“真值”仅指实际见证视角的条件渲染代价差，不是动捕误差。后续视角与当前帧的可见集合可能不同。

[校准对照](../results/v3b/learn/calibration/summary.csv)保留初始直接预测、恒零、训练日志线性拟合，以及用先前成熟标签作岭回归四种。直线斜率限制在 0 到 1。训练日志来自优化器更新前同一步的输出，模型自身在变化。历史岭回归最多取 8 个先前窗口，斜率与截距使用单位二次惩罚。每个预测必须晚于上一个窗口的第 4 个未来时刻，先锁定本次选择再写入本次代价。该校准复核在发现原始偏差后提出，属于开发期探索。

| 几何模型，相机收益 MAE，毫米等价量 | 恒零 | 直接 | 训练直线 | 已见历史岭回归 |
|---|---:|---:|---:|---:|
| desk，42 个种子窗口 | 0.170 | 0.201 | 0.214 | 0.182 |
| xyz，57 个种子窗口 | 0.127 | 0.184 | 0.197 | 0.157 |

历史岭回归降低直接预测误差，仍未超过恒零。在 desk 上完全不接受相机，在 xyz 上接受了 30/57 个窗口，平均门控收益为 −0.00350 毫米等价量。直接预测分别接受 8/42 和 27/57 个窗口，平均门控收益 −0.00704、−0.00181。降低预测 MAE 不足以保证安全传播。

~~~bash
for s in desk xyz; do
  for stage in seal measure; do
    python -B experiments/v3b_learn_frozen.py "$stage" --root "$TUM" --scene "1_$s" \
      --track "$BASE/${s}_40/track.csv" --folder "$OUT/frozen/$s" --fit "$OUT/fit"
  done
done
python -B experiments/v3b_learn_report.py forecast --source "$OUT/frozen" --output "$OUT/forecast"
python -B experiments/v3b_learn_calibrate.py predict --source "$OUT/frozen" \
  --fit "$OUT/fit" --output "$OUT/calibration"
~~~

## 同一地图和同一候选的单次干预

[按方法汇总](../results/v3b/learn/frozen/mean.csv) · [逐种子](../results/v3b/learn/frozen/summary.csv) · [desk](../results/v3b/learn/frozen/desk_scores.csv) · [xyz](../results/v3b/learn/frozen/xyz_scores.csv) · [相机复算](../results/v3b/learn/calibration/maps.csv)

冻结 14 个 desk、19 个 xyz 的标准融合前缀，每次选择距离留出视角 7 对的最近写图时刻，所有分支锁定 204 个位置。每窗 37 路，包含原融合、三个确定性控制、六个训练臂的三种子以及几何模型的五个推断消融各三种子。共 1221 路物理地图，原始及限幅投影各一次，共 2442 行。同窗统一检查输入图、位置摘要、有效射线、边缘、通道数和修复减破坏的守恒关系。读取即时效果时，暂缓相当于提交原始融合。等待接受与撤回只有在后续连续写入中才发生。

下表为相对同一窗口原融合的共同命中 L1 差值，单位 cm，限幅投影。先对每段的全部有效共同命中取总绝对误差差除以总命中数，模型再按三种子平均。负数有利。

| 序列 | 解析 | Adam-8 | LM | MLP | 全注意力 | 几何 | 去历史 | 错配 | 仅下一时距 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| desk | −0.00169 | −0.00292 | −0.00148 | −0.00186 | −0.00119 | −0.00155 | −0.00039 | −0.00146 | −0.00171 |
| xyz | −0.00216 | −0.00233 | −0.00230 | −0.00130 | −0.00125 | −0.00131 | −0.00021 | −0.00131 | −0.00115 |

几何与三类确定性控制的变化都很小。原始投影下几何模型的共同命中变化为 −0.00154 和 −0.00131 cm。两段即时单次读出都没有超过 Adam-8。xyz 的错配结果也和原几何接近。

对每一相机选择，把预测锁定后从相同点集、相同权重的强制应用与禁止应用两个分支中取出对应的真实地图。直接开关在 99 个窗口与两种投影下的 198 次选择全部复现原输出图摘要。限幅命中 L1 在 desk 上从禁止修正 8.12994 到直接预测 8.12992 cm；xyz 从 6.66765 到 6.66754 cm，历史岭回归为 6.66761 cm。不同开关还可改变分裂和连续编辑排序。该复核不向后传递位姿，不代表整段跟踪已改善。预测与实际相机影响量的标定仍不足。

~~~bash
for s in desk xyz; do
  python -B experiments/v3b_learn_frozen.py render --root "$TUM" --scene "1_$s" \
    --track "$BASE/${s}_40/track.csv" --folder "$OUT/frozen/$s" --fit "$OUT/fit"
done
python -B experiments/v3b_learn_report.py frozen --source "$OUT/frozen" --output "$OUT/frozen_report"
python -B experiments/v3b_learn_calibrate.py check --source "$OUT/frozen" \
  --fit "$OUT/fit" --output "$OUT/calibration"
~~~

## 持续动作干预

[动作汇总](../results/v3b/learn/actions/mean.csv) · [实际动作与复核](../results/v3b/learn/actions/events.csv)。使用同一个几何模型种子 11。no_wait 关闭等待选择，no_undo 不撤回已经接受的动作，no_pose 不用相机，no_split 禁止分裂，force_pose 使用候选相机，immediate 用本帧与历史的局部收益直接仲裁。即时仲裁不产生等待和后悔分数，但连续量仍使用同一个训练网络。

| 运行方式 | desk 限幅 L1 cm | desk 2 cm % | xyz 限幅 L1 cm | xyz 2 cm % |
|---|---:|---:|---:|---:|
| 完整 | 9.3329 | 27.081 | 7.7767 | 41.916 |
| 不等待 | 9.3672 | 27.116 | 7.8038 | 42.001 |
| 不撤回 | 9.3800 | 26.910 | 7.8084 | 41.936 |
| 不用相机 | 9.3332 | 27.107 | 7.7911 | 41.872 |
| 禁止分裂 | 9.3573 | 27.185 | 7.7980 | 41.869 |
| 强制相机 | 9.3529 | 26.982 | 7.7830 | 41.991 |
| 即时仲裁 | 9.3485 | 27.005 | 7.7830 | 42.486 |

在本种子两段，关闭等待和撤回都会使 L1 变大。以共同命中复核时，完整和不撤回相对 seed 的 desk 变化分别为 −0.03287 和 +0.01031 cm，xyz 分别为 −0.04985 和 −0.02128 cm。关闭等待在两段反而有略高的 2 cm 正确率。禁止分裂时 desk 的 2 cm 为本表最高，几何代价不支持单向增加分裂。当前结果来自一次闭环策略干预，后续关联和高斯数随之改变；不能将全部差异分摊给单个位置，也不能据此声称三种子稳定。

~~~bash
for p in no_wait no_undo no_pose no_split force_pose immediate; do
  for s in desk xyz; do
    python -B experiments/v3b_learn_run.py --root "$TUM" --scene "1_$s" \
      --track "$BASE/${s}_40/track.csv" --arm geo --seed 11 --policy "$p" \
      --model "$OUT/fit/geo_11/model.pt" --reference "$OUT/live/1_${s}_seed_0_full" \
      --folder "$OUT/live/1_${s}_geo_11_$p"
  done
done
python -B experiments/v3b_learn_report.py live --source "$OUT/live" --output "$OUT/actions" \
  --methods --policies no_wait no_undo no_pose no_split force_pose immediate --seeds 11
~~~

## 三种子持续回放

[均值与主指标](../results/v3b/learn/live/mean.csv) · [分种子明细](../results/v3b/learn/live/summary.csv) · [每次写图](../results/v3b/learn/live/events.csv) · [每个查询](../results/v3b/learn/live/scores.csv)

18 次完整网络回放覆盖 1539 个建图时刻、594 次双投影读出。三种架构使用相同源数据、相同初始化来源权限，以及每次 204 个待编辑位置与共用的 16 次分裂上限。每条分支首个动作分歧后，重新关联、重新选点，因而不能把持续结果解释成固定身份干预。下表按三种子等权平均。共同命中列相对 seed 逐臂取交集后重算，各模型之间的交集并不相同。

| 序列与模型 | 原始 L1 cm | 限幅 L1 cm | 限幅共同命中差 cm | 2 cm % | 5 cm % | 10 cm % | 过近 % | 漏面 % | PSNR dB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| desk 几何 | 9.3682 | 9.3465 | −0.01953 | 27.064 | 60.026 | 80.006 | 15.279 | 1.444 | 12.334 |
| desk 全注意力 | 9.3994 | 9.3762 | +0.01100 | 27.015 | 59.929 | 79.964 | 15.300 | 1.444 | 12.328 |
| desk MLP | 9.3853 | 9.3614 | −0.00283 | 27.089 | 60.019 | 79.969 | 15.303 | 1.444 | 12.325 |
| xyz 几何 | 7.7852 | 7.7852 | −0.04271 | 42.091 | 76.557 | 86.058 | 9.618 | 1.181 | 14.742 |
| xyz 全注意力 | 7.8011 | 7.8011 | −0.02771 | 42.065 | 76.570 | 86.030 | 9.653 | 1.181 | 14.728 |
| xyz MLP | 7.7890 | 7.7890 | −0.04004 | 42.163 | 76.632 | 86.130 | 9.552 | 1.178 | 14.735 |

几何模型的限幅命中 L1 对同种子普通注意力 6/6 更低，对 MLP 仅 3/6。相对普通注意力差值最小的一项是 xyz 种子 47，仅 0.000156 cm。相对原融合，几何模型在两段三种子的共同命中 L1 均下降，均值改善约 0.20 和 0.43 毫米。xyz 的 2 cm 从 42.828% 降到 42.091%，且几何的命中 L1 不及同段 Adam-8 的 7.7711 cm。这里没有可靠的跨物理空间、等时或消费端优势结论。

**等待、确认与撤回。** 几何模型六次回放共请求暂缓 15133 个位置，在下一独立观测上接受 3938 个。撤回 6195 个已提交动作，其中 769 个包含子点退役；撤回数和延期接受数的操作集合不同。即时和延期合计分裂 2676 次，最后未复核的建议 283 个。没有因版本失效而套用旧动作。该线不修订原 C0 位姿，过期逻辑由单元测试与联合系统另行验证。这种提交机制确实减少了无条件分裂，不能把减少分裂直接当成独立结构贡献。

~~~bash
for seed in 11 29 47; do
  for m in geo plain mlp; do
    for s in desk xyz; do
      python -B experiments/v3b_learn_run.py --root "$TUM" --scene "1_$s" \
        --track "$BASE/${s}_40/track.csv" --arm "$m" --seed "$seed" \
        --model "$OUT/fit/${m}_${seed}/model.pt" --reference "$OUT/live/1_${s}_seed_0_full" \
        --folder "$OUT/live/1_${s}_${m}_${seed}_full"
    done
  done
done
python -B experiments/v3b_learn_report.py live --source "$OUT/live" \
  --output "$OUT/live_report" --methods geo plain mlp
~~~

## 固定种子的监督消融

[重新训练后的持续对照](../results/v3b/learn/ablation/mean.csv)。上述冻结试验对全 18 个模型逐个读出。持续回放的三项额外训练消融只取种子 11，以免将三种子冻结结果误作三种子持续验证。

| 训练条件 | desk 限幅 L1 cm | desk 2 cm % | xyz 限幅 L1 cm | xyz 2 cm % |
|---|---:|---:|---:|---:|
| 完整几何 | 9.3329 | 27.081 | 7.7767 | 41.916 |
| 去历史 | 9.3823 | 26.984 | 7.8032 | 42.538 |
| 错配可见性 | 9.3579 | 27.059 | 7.7947 | 41.906 |
| 仅下一时距 | 9.3648 | 27.049 | 7.7926 | 42.276 |

本种子完整几何的命中 L1 在两条轨迹均低于三项消融。去历史和只用下一时距在 xyz 的 2 cm 又同时更高。去历史还影响直接删除的证据和教师，不能对其差异作纯粹的网络归因。控制、主比较、操作与训练目标消融共 44 次独立持续回放、3762 个写图时刻、1452 行末图评分，另有同前缀单次干预。所有这些均来自同一办公室的两条开发轨迹。

~~~bash
for m in no_history wrong_visibility short; do
  for s in desk xyz; do
    python -B experiments/v3b_learn_run.py --root "$TUM" --scene "1_$s" \
      --track "$BASE/${s}_40/track.csv" --arm "$m" --seed 11 --model "$OUT/fit/${m}_11/model.pt" \
      --reference "$OUT/live/1_${s}_seed_0_full" --folder "$OUT/live/1_${s}_${m}_11_full"
  done
done
python -B experiments/v3b_learn_report.py live --source "$OUT/live" \
  --output "$OUT/ablation" --methods no_history wrong_visibility short --seeds 11
~~~
