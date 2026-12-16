# 第二阶段 · 投影导数与历史支持

[统一规划](IROS_SYSTEM.md) · [第一阶段的误差来源](V3_MAP.md) · [可微投影](../src/splatgain/v3b_map_projection.py) · [跨实现数值](../results/v3b/map/parity.csv)

## 限幅时，中心与协方差如何求导

原始 Tiled 和第一阶段临时剪切的前向读出保留。新建 BoundedTiled，只更换投影与梯度传回。相机坐标 $p=(x,y,z)$，$s=(x/z,y/z)$，焦距向量 $f$。高斯中心始终按 $f s+c$ 投影，使用未截断的雅可比 $J_0$。仅计算投影协方差时，把 $s$ 限制到图像两边各扩展 15% 后的范围，记限幅值为 $b$。自研像素中心为整数，传给 gsplat 的主点另加 0.5。

设 $e_i$ 在第 $i$ 个方向未截断时为 1，否则为 0。构造 $J_{ii}=f_i/z$ 和 $J_{i3}=-f_i b_i/z$。于是

$$
\partial_{x_i}J_{i3}=-e_i f_i/z^2,\qquad
\partial_z J_{i3}=-(1+e_i)J_{i3}/z.
$$

因此饱和后横向导数消失，深度导数仍保留一项。设 $A$ 是相机坐标系下的旋转尺度轴，$L=JA$。投影协方差 $S=LL^\top+0.09I$。由 $dL=2(dS)L$ 取得轴和中心的梯度，加上 $J_0$ 传回的均值项。旋转按世界坐标左扰动，相机按世界到相机变换的左扰动。只对 RGB、未归一化深度矩和不透明度回传。硬深度为累积不透明度首次达到 0.5 时的中心深度，无命中记 0，只用于评分。

### 与 gsplat 对齐的测量

同一份高斯按身份和相机深度排序，先剔除 $z \le 0.05$ m，保留马氏距离平方不超过 64 的项。两侧都用深度升序的完整透射率乘积、相同不透明度与背景。自研侧使用 FP64 的原生 Tiled CUDA 核。[gsplat 1.5.3](https://pypi.org/project/gsplat/1.5.3/) 侧直接调用 CUDA proj 及其梯度，再用独立的 FP32 PyTorch 扫描执行同一截断与硬深度定义。未调用第三方默认的提前结束或低不透明度剔除。该实验检查投影和共同合成口径。原生完整渲染器间的差别另见[第一阶段测量](../results/v3/opt/profile_renderer.csv)。

合成样例检验双向饱和、单向饱和、近裁剪和未限幅区域。在 71 个参数方向对屏幕表示做中心差分，在原生 CPU 光栅上再按六组参数做联合方向差分。实采使用给定轨，fr1/desk、xyz、room、fr2/desk、fr3/long_office_household 各 3 个视角。每张选择 4096 个高斯，优先抽至多四分之一的近层高斯，取 96 个可见中心附近像素和图像中心。全图用于核对第一阶段临时剪切，跨库导数比较限于抽取的 1455 条射线。未读查询像素来决定是否编辑地图。

| 比较 | 15 个实采视角中的最大误差 |
|---|---:|
| 新旧限幅读出，六通道最大绝对差 | 3.11 × 10⁻¹⁵ |
| 共同合成的 RGB、深度矩、不透明度最大绝对差 | 4.46 × 10⁻⁵、1.26 × 10⁻⁴ m、5.28 × 10⁻⁵ |
| 硬深度最大绝对差 | 4.92 × 10⁻⁷ m，误差大于 10⁻⁵ m 的 0 / 1455 |
| 中心、旋转、对数尺度的梯度相对 L2 | 1.88 × 10⁻⁴、1.77 × 10⁻⁴、1.15 × 10⁻⁴ |
| 不透明度 logit、RGB 的梯度相对 L2 | 1.44 × 10⁻⁵、2.04 × 10⁻⁵ |
| 相机六维梯度相对 L2 | 2.93 × 10⁻⁴ |

采用随机上游向量，绝对梯度随向量和焦距尺度变化。相机梯度单分量最大绝对差为 1.53，详见原表。首次输出时颜色梯度的最大值覆盖了同名颜色前向误差字段，已拆分字段并完整复跑。这个抽样检查覆盖不了所有深度排序交点、精确饱和边界或任意重叠密度。未更改原生默认接口。运行时复用已编译的 CUDA 扩展，未做独占速度论证。

~~~bash
export PYTHONPATH=src:. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest discover -s tests -p 'test_v3b_map*.py' -v
python -B experiments/v3b_map_parity.py --tum "$TUM" --bench "$PRIOR/bench" \
    --output results/v3b/map/parity.csv
~~~

TUM 指向标准数据集根目录，PRIOR 指向第一阶段工作目录。本轮沿用 PyTorch 2.8.0+cu128、CUDA Toolkit 12.8 与 gsplat 1.5.3。测试和训练数据划分沿用统一规划。

## 逐贡献者与透射率核对

用第一阶段已封存的七条 C7 自主轨和同前缀 D5 优化末图。读取前逐图核对输入和输出摘要。原定 305 个查询，fr2/desk 的 [18 个无参考项](../results/v3b/map/unscored.csv)仍单列。对每个可评分查询、每张图各保存原生与限幅投影。每份本地文件含 $0.05<z\le0.30$ m 内所有高斯的 ID、屏幕中心、相机深度、二维协方差、峰值不透明度和颜色。可按任意整数像素重算该层的完整贡献顺序。

直接核验中心与四个象限中心，共 [5740 条射线](../results/v3b/map/rays.csv)。每个贡献者记录马氏距离平方、实际 alpha、乘入前后透射率和颜色权重。按深度与 ID 排序，令 $T_i=\prod_{j<i}(1-\alpha_j)$，$w_i=T_i\alpha_i$。逐条验证 $\sum_i w_i+T_{\mathrm{end}}=1$，最大绝对差 3.56 × 10⁻¹⁵。每个视角都另从磁盘重建中心射线并检查摘要。本地保留大数组，仅提交数值表、哈希与[生成代码](../experiments/v3b_map_trace.py)。

| 轨迹 | 每图探针数 | 原生 D0 在 30 cm 内穿越 0.5 | 原生 D5 | 限幅后 D0 / D5 |
|---|---:|---:|---:|---:|
| fr1/desk | 70 | 0 | 0 | 0 / 0 |
| fr1/desk2 | 75 | 0 | 0 | 0 / 0 |
| fr1/xyz | 95 | 0 | 0 | 0 / 0 |
| fr1/room | 165 | 10 | 1 | 0 / 0 |
| fr2/xyz | 450 | 0 | 0 | 0 / 0 |
| fr2/desk | 270 | 270 | 270 | 0 / 0 |
| fr3/long_office_household | 310 | 310 | 310 | 0 / 0 |

原生读出的 2257124 个近层足迹记录，中心全部在成像范围外。限幅后这五个像素上的近层贡献全部消失。D0 在 room 有 10 / 165 条受影响，优化后只有 1 / 165，说明即使参考位姿和剪裁面不变，改变地图参数也可能改变该故障。探针不能替代全图评测，未将多条射线计成独立样本。

~~~bash
python -B experiments/v3b_map_trace.py --tum "$TUM" --prior "$PRIOR" --folder work/map/rays \
    --output results/v3b/map 1_desk 1_desk2 1_xyz 1_room 2_xyz 2_desk 3_long_office_household
~~~

从项目根目录用 experiments.v3b_map_trace.replay(path, x, y) 可读取任意射线。每个文件名由查询编号、D0 或 D5、raw 或 bounded 组成，目录按序列区分。这里记录的是相机坐标下的投影近层，不能将其视为传感器真的测到了五厘米目标。

## 发生位姿漂移时，按高斯审核还是整图提交

[持续更新程序](../experiments/v3b_map_replay.py) · [逐行审核](../src/splatgain/v3b_map_guard.py) · [逐次写入](../results/v3b/map/live/events.csv) · [成对读出](../results/v3b/map/live/scores.csv) · [汇总](../results/v3b/map/live/summary.csv)

锁住同一条自主轨，每 8 对传感器输入安排一次写图，每 40 对的最后一对仍留给评测。每 5 个预定写图时刻，从已到达的至多 12 张关键帧中保留 3 张较早的独立审核帧。最近两帧不进入审核集。其余关键帧按近期、历史、跨基线分组做 4 步 D5 优化。审核帧不参与本次拟合与可见性初始化，但已参加早先的融合，不能据此宣称分布外独立验证。这批拟合与第一阶段 L5 的留帧数和末次时钟不同。各轨内三种更新的拟合日程一致。程序完全封存后才在独立进程读查询。

- base 维持 SeedMap。direct 直接采用本窗口提案，review 立即逐行审核。delay 先写入融合底图，在下一次真正到达且能定位的建图输入上追加一名见证，验证旧版仍是父状态，决定是否接受上一批的编辑，再进入本次正常融合。若序列终止仍没有见证，提案不提交。等待的是下一次建图输入，未读取被留出的查询。
- 对每个已有高斯及提案，分别投影到各历史帧测可见性。深度差小于 $0.02+0.004d^2$ m 计同一表面。比测量更远时可能被挡住，不把它当成自由空间冲突。整块 3×3 深度都比候选明显远时才记一次冲突。旧、新位置均需至少两次同面支持，支持数不减少、冲突数不增加，截断深度差与颜色差的组合代价不能增加。再限制位移、尺度与透明度变化。未通过的行恢复原参数。该中心判据未建模完整的多高斯沿射线竞争。
- 拆分须两行同时通过，删除须有至少两次独立自由空间冲突且无同面证据。返回逐行到原父点的 gather，由调用者管理永久身份、版本和过期。此处 D5 不变化拓扑，结构检查另有自动测试。连续方案后来会产生不同的新点和匹配，不能按等点比较。
- D5_k32 是第一阶段的整段末图重优化，仅在初始与输出摘要都核对通过时列入。R5 无相同前缀的 D5_k32。R5 使用 desk2 的恢复后 C5 路径，C7 为其它三段重定位轨。未将轨迹参考用于在线审核。本组只有地图编辑会影响关联，完整跟踪与建图反馈由联合系统单列。

下表均为限幅投影末图。两种投影、到达前与末图共 1428 条评分，四策略 1672 个预定写入时刻。几何按有效深度统计，命中 L1、缺失每条罚 1 m、共同命中、边缘质量、过近、过远、漏面与全图色差分别列出。未在每个分支上另计 LPIPS。

| 轨迹 | 方案 | 命中 L1 cm | 2 cm % | 5 cm % | 10 cm % | 过近 % | 过远 % | 漏面 % | PSNR dB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| desk2 R5 | base | 13.40 | 25.00 | 49.25 | 70.99 | 15.24 | 11.83 | 1.94 | 11.49 |
| desk2 R5 | direct | 23.50 | 3.83 | 11.42 | 29.70 | 3.07 | 60.10 | 7.13 | 9.83 |
| desk2 R5 | review | 13.42 | 25.14 | 49.34 | 70.99 | 15.26 | 11.81 | 1.94 | 11.48 |
| desk2 R5 | delay | 13.40 | 25.09 | 49.38 | 70.97 | 15.24 | 11.85 | 1.94 | 11.46 |
| xyz C7 | base | 6.51 | 48.55 | 80.19 | 88.08 | 10.02 | 1.31 | 0.60 | 14.31 |
| xyz C7 | direct | 6.61 | 37.18 | 68.77 | 87.95 | 3.62 | 7.48 | 0.96 | 13.13 |
| xyz C7 | review | 6.79 | 41.37 | 77.57 | 88.12 | 9.91 | 1.37 | 0.60 | 13.87 |
| xyz C7 | delay | 6.88 | 40.26 | 75.60 | 88.18 | 9.80 | 1.42 | 0.60 | 13.81 |
| xyz C7 | D5_k32 | 5.93 | 41.90 | 76.45 | 90.03 | 2.96 | 6.09 | 0.93 | 14.05 |
| desk C7 | base | 10.69 | 22.03 | 53.11 | 77.69 | 20.07 | 1.48 | 0.76 | 13.02 |
| desk C7 | direct | 7.39 | 33.30 | 69.39 | 84.72 | 8.12 | 5.19 | 1.98 | 13.02 |
| desk C7 | review | 10.63 | 22.99 | 53.51 | 77.76 | 19.99 | 1.48 | 0.76 | 12.98 |
| desk C7 | delay | 10.57 | 23.52 | 54.02 | 77.84 | 19.89 | 1.51 | 0.76 | 12.93 |
| desk C7 | D5_k32 | 7.33 | 29.71 | 67.68 | 85.28 | 9.07 | 4.32 | 1.33 | 13.24 |
| room C7 | base | 35.53 | 9.00 | 20.82 | 32.58 | 46.50 | 12.87 | 8.04 | 9.19 |
| room C7 | direct | 35.38 | 5.26 | 14.02 | 27.33 | 37.82 | 24.11 | 10.74 | 8.91 |
| room C7 | review | 35.59 | 9.01 | 20.78 | 32.57 | 46.52 | 12.87 | 8.04 | 9.16 |
| room C7 | delay | 35.58 | 9.03 | 20.79 | 32.55 | 46.58 | 12.86 | 8.01 | 9.14 |
| room C7 | D5_k32 | 34.23 | 8.05 | 19.39 | 32.99 | 36.60 | 20.70 | 9.71 | 9.29 |

**desk2 R5 的错远被阻止，但 xyz 仍不稳。** R5 直接写入的过远率由 11.83% 升至 60.10%，逐行审核后为 11.81%。审核 1967509 行次中，仅 47747 行次通过，1848836 行次没有充分支持。审核后命中 L1 反而比原融合多 0.021 cm。xyz 的 2 cm 从 48.55% 降至 41.37%，多等一帧后为 40.26%。room 的审核通过 88772 / 8348767 行次，主要结果接近不动。desk 直接写入改善命中 L1 和细几何，但漏面从 0.76% 增至 1.98%。审核撤回了其中很多有用修改。现有局部支持条件能抑制个别严重失败，还不能代替原融合成为默认策略。

首次 desk2 R5 和 xyz C7 的 review 在输出事件表时缺少拆分和删除计数字段，已补全表头并从已封存臂恢复，未完成分支保留目录并从该臂起点重跑。汇总旧版 base 和 direct 事件时也检查这两栏，只给本身没有结构操作的两类初始记录补零。按时钟、查询和几何分母逐项复核。事件中 ms 是共享服务器上已解码建图输入到求解完成的开发记录，未包括消费者交付。

~~~bash
export PYTHONPATH=src:. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for item in desk2_R5 xyz_C7 desk_C7 room_C7; do
    seq=${item%_*}
    track="$PRIOR/track/$seq/C7/track.csv"
    if [ "$item" = desk2_R5 ]; then track="$PRIOR/track/recovery/1_desk2/C5/track.csv"; fi
    if [ "$item" = room_C7 ]; then track="$PRIOR/track/1_room/C7/track.csv"; fi
    python -B experiments/v3b_map_replay.py "$TUM/rgbd_dataset_freiburg1_$seq" \
      --track "$track" --folder "work/map/$item"
    python -B experiments/v3b_map_score.py "$item" --tum "$TUM" --folder work/map --prior "$PRIOR"
done
python -B experiments/v3b_map_score.py desk2_R5 xyz_C7 desk_C7 room_C7 \
    --folder work/map --collect results/v3b/map/live
~~~

## 换前端后，审核能否稳定保护细几何

[各臂事件](../results/v3b/map/controls/events.csv) · [逐查询](../results/v3b/map/controls/scores.csv) · [控制组](../results/v3b/map/controls/summary.csv)

补齐 xyz 的 C0 相邻帧、C2 原冲突回退和 desk2 的 C7 首次失跟轨。和上一组的 xyz C7 一起读表。补充部分有 1104 个写图时刻、954 条成对读数。desk2 C7 每臂在 78 个计划写入中成功 59 次，另外 19 次原样保留。R5 和 C7 同时改变了恢复与前端约束，二者不能直接作为一次恢复的净效果。

| 限幅末图 | 原融合 2 cm % | direct | review | delay | 第一阶段 D5 末图 32 步 |
|---|---:|---:|---:|---:|---:|
| xyz C0 | 42.83 | 4.73 | 38.50 | 36.41 | 5.35 |
| xyz C2 | 35.71 | 6.74 | 30.70 | 29.10 | 7.06 |
| xyz C7 | 48.55 | 37.18 | 41.37 | 40.26 | 41.90 |
| desk2 C7 | 20.13 | 19.25 | 20.24 | 20.27 | 24.19 |

xyz 三种轨迹上审核均阻止了部分损失，却都没有回到原融合，再等一帧核验也没有改善。C0 的直接写入将过远率从 3.07% 增至 62.32%，审核后为 3.10%。审核后的 10 cm 85.84% 略高于原始 85.80%，但 2 cm 仍下降 4.33 个百分点。desk2 C7 直接写入的命中 L1 从 14.49 降至 13.32 cm，漏面却从 4.68% 增至 9.15%。这些数据仍来自同一办公室开发集。

~~~bash
for item in xyz_C0 xyz_C2 desk2_C7; do
    seq=${item%_*}
    case "$item" in
        xyz_C0) track="$PRIOR/base/xyz_40/track.csv" ;;
        xyz_C2) track="$PRIOR/bench/1_xyz_C2/track.csv" ;;
        desk2_C7) track="$PRIOR/track/1_desk2/C7/track.csv" ;;
    esac
    python -B experiments/v3b_map_replay.py "$TUM/rgbd_dataset_freiburg1_$seq" \
        --track "$track" --folder "work/map/$item"
    python -B experiments/v3b_map_score.py "$item" --tum "$TUM" --folder work/map --prior "$PRIOR"
done
python -B experiments/v3b_map_score.py xyz_C0 xyz_C2 desk2_C7 --folder work/map \
    --collect results/v3b/map/controls
~~~

## 固定中心和名义面积的局部更新

[实现](../src/splatgain/v3b_map_surface.py) · [事件](../results/v3b/map/surface/events.csv) · [面积核验](../results/v3b/map/surface/area.csv) · [逐帧结果](../results/v3b/map/surface/scores.csv) · [汇总](../results/v3b/map/surface/summary.csv)

将中心、方向、颜色、不透明度、法向宽度、出生和后续关联锁回原融合。每个已达关键帧只给此前已有的高斯投票。相对上次投票相机至少移动 4 cm 或转过 3° 才计一次。中心和距它约一个投影标准差的四个像素提供观测。如果中心测量比高斯深 10 cm 以上且至少三个旁侧像素也更远，计一次中心冲突。中心得到同面支持而有旁侧像素更远，计一次边界冲突。不把更近的遮挡物当成该点的自由空间证据。

target 至少有两次冲突后，按冲突数占支持与中心冲突总次数的比例，把两条切向标准差从原宽连续收窄，最窄倍率为 $0.5/0.62$。后续新增的有效支持能减小收窄幅度。投票服务于只追加 ID 的融合，形状只在生成发布版本时改变。重关联或改锚后要依据新坐标重建投票证据。mean 对所有点采用统一倍率，使两种方案的 $\sum_i \sigma_{i1}\sigma_{i2}$ 相等。四份末图最大相对面积差为 3.44 × 10⁻⁷。all 全部采用最窄倍率。这个面积约束不保证实际像素覆盖、投影方向或时间成本相等。到达前只比较 base 与 target。四段共 418 个预定写图时刻，972 条评分。

| 限幅末图 | target 修改点数 | 命中 L1 cm，base / target / mean / all | 2 cm %，base / target / mean / all |
|---|---:|---:|---:|
| desk2 R5 | 95285 | 13.40 / 13.63 / 13.43 / 13.81 | 25.00 / 23.87 / 24.71 / 22.80 |
| xyz C7 | 14564 | 6.51 / 6.29 / 6.49 / 6.30 | 48.55 / 48.45 / 48.45 / 46.74 |
| desk C7 | 39563 | 10.69 / 10.23 / 10.64 / 9.99 | 22.03 / 22.65 / 22.20 / 24.42 |
| room C7 | 123066 | 35.53 / 35.27 / 35.38 / 33.98 | 9.00 / 8.86 / 8.94 / 8.35 |

局部收窄在三段的命中 L1 优于同名义面积均匀处理，desk2 R5 失败。room 的 all 使命中 L1 最低，但每个漏面罚 1 m 后约 42.03 cm，高于 base 的 40.71 和 target 的 40.58 cm。xyz 的 target 缓解了持续审核丢失细几何的问题，但仍低于原融合 0.11 个百分点。在 desk2 R5 对齐漂移较大时，中心冲突票不能作为可靠的删减依据。

~~~bash
for item in xyz_C7 desk2_R5 desk_C7 room_C7; do
    seq=${item%_*}
    track="$PRIOR/track/$seq/C7/track.csv"
    if [ "$item" = desk2_R5 ]; then track="$PRIOR/track/recovery/1_desk2/C5/track.csv"; fi
    if [ "$item" = room_C7 ]; then track="$PRIOR/track/1_room/C7/track.csv"; fi
    python -B experiments/v3b_map_surface.py "$TUM/rgbd_dataset_freiburg1_$seq" \
        --track "$track" --folder "work/map/$item"
done
python -B experiments/v3b_map_surface_report.py desk2_R5 xyz_C7 desk_C7 room_C7 \
    --folder work/map --output results/v3b/map/surface
~~~

## 审核后继续分离中心和其余参数

[531 个预定写入时刻](../results/v3b/map/effects/events.csv) · [446 条逐查询读数](../results/v3b/map/effects/scores.csv) · [汇总](../results/v3b/map/effects/summary.csv)

在相同传感器窗口上按原 review 规则审核，再把每次通过的提案拆成两个独立持续路径。locked 冻结原融合中心，只采用其余参数，centre 只采用中心。每次都在各自演化出的地图上求解下一批更新。base 是已封存的同一份基线，重复读出检查计数和误差没有变化。accepted 字段计入审核通过的父行数，之后还要按本组干预掩码选择实际提交的参数。以下均按限幅末图读取。

| 轨迹 | 策略 | 末图点数 | 2 cm % | 命中 L1 cm | PSNR dB | 后续匹配或增点计数变化的时刻数 |
|---|---|---:|---:|---:|---:|---:|
| xyz C7 | base | 115189 | 48.55 | 6.51 | 14.31 | 0 |
| xyz C7 | locked | 115189 | 45.31 | 6.62 | 13.93 | 0 |
| xyz C7 | centre | 126134 | 42.57 | 6.73 | 14.08 | 94 |
| xyz C7 | review | 125859 | 41.37 | 6.79 | 13.87 | 94 |
| desk2 R5 | base | 237159 | 25.00 | 13.40 | 11.49 | 0 |
| desk2 R5 | locked | 237159 | 25.05 | 13.39 | 11.48 | 0 |
| desk2 R5 | centre | 237974 | 25.08 | 13.42 | 11.49 | 72 |
| desk2 R5 | review | 237760 | 25.14 | 13.42 | 11.48 | 73 |

两段都在第 32 对第一次拟合。centre 在下一次第 40 对即改变了匹配或增点计数。xyz 的 locked 分支虽保持原融合中心和点数，2 cm 仍下降 3.24 个百分点，说明损失也可来自其它参数。只开放中心的分支损伤更大。两分支已发生重新关联和后续重拟合，不能把净损失简单相加，也不能由匹配数相同推断任意策略间逐点 ID 相同。desk2 R5 的两种限制都没有复现整图直接更新的大幅错远。

~~~bash
for item in xyz_C7 desk2_R5; do
    seq=${item%_*}
    track="$PRIOR/track/xyz/C7/track.csv"
    if [ "$item" = desk2_R5 ]; then track="$PRIOR/track/recovery/1_desk2/C5/track.csv"; fi
    python -B experiments/v3b_map_replay.py "$TUM/rgbd_dataset_freiburg1_$seq" \
        --track "$track" --folder "work/map/effects/$item" --arms base locked centre
    python -B experiments/v3b_map_score.py "$item" --tum "$TUM" \
        --folder work/map/effects --prior "$PRIOR" --arms base locked centre
done
python -B experiments/v3b_map_score.py xyz_C7 desk2_R5 --folder work/map/effects \
    --arms base locked centre --collect results/v3b/map/effects
python -B -m unittest discover -s tests -p 'test_v3b_map*.py' -v
~~~

同一路径复跑首先校验记录与输出。首次批处理中 desk2 R5、xyz C7 两个旧版事件表失败均保留在工作目录，恢复后七条轨迹的四种主策略均有完整封存记录。所有时间均来自并发开发任务，本文不据此估算独占部署性能。没有额外开启正式未见空间。
