# v3 共视跟踪、改锚与重定位实测

2026-12-16 北京时间 · [唯一规划](IROS_SYSTEM.md) · [轨迹](../results/v3/track/fr1/trajectories.csv) · [地图](../results/v3/track/fr1/maps.csv) · [逐视角](../results/v3/track/fr1/views.csv)

本页为实验记录。TUM fr1/desk、fr1/xyz 属于同一已见办公室。每 40 对留 1 对，不进跟踪、重定位、配准或写图。传感器以外的相机只在轨迹封存后评分。两条分别有 559、773 个传感器时刻，轨迹匹配参考 559、771 个，建图 72、99 张，查询 14、19 张。以下是 D54 并发开发实跑，没有独占速度或板端主张。

## 逐臂含义

- C0 为原相邻 RGB-D 跟踪及 SIFT 恢复。C1 每 8 对尝试固定关键帧直连。C2 对两种相对位姿相差超过 20 mm 或 1° 的直连拒绝。C2 只在两条轨迹接受时刻完全相同的条件下重组，保留共同失跟。
- C3 把 C0 封存的逐帧相对运动接在上一次已接受姿态之后。每 8 对在最近 8 个关键帧中按深度一致的投影覆盖选择至多 3 个。对比相邻先验和按实际间隔外推的常速度初值，做 4、2、1 倍步长图像金字塔上的联合 LM。每层最多四次，雅可比用点面残差与灰度残差，尺度为 12 mm 与 12 灰度级，权重为 1/(1+r²)。接受试步时按相同源点集合计算截断深度和光度绝对误差，投影越界计满损。试步准则与局部法方程目标不同。
- 对应数、12 格内点分布、六维信息矩阵谱、平移和旋转 Schur 补、相邻先验差与历史帧交叉检验见[事件](../results/v3/track/fr1/events.csv)。约束需至少 140 个内点、6 个有效格、条件数不超过 10⁵、两个 Schur 补最小特征值均至少 10⁴。候选改动最多 40 mm 和 2°。验证图为 i−4 的传感器帧，不参与这一窗口的拟合或建图，仍与前端共享原始里程计。至少 5 格有效，至少一半的格损失增加不超 0.01，平均和最差格增加上限分别为 0.01 和 0.12。拒绝后沿用 C0 相对运动。
- C3W 只用修正后的位姿写图，不传给下一帧，后续仍读取改过的融合历史。C4 在 C3 的来源中加入融合前旧图，按 4×4 像素格取最近中心，最多 3000 个，第二张图后要求重复支持。C4 用旧高斯中心和颜色，未用完整椭球光栅化的可见权。
- C5 从 C3 增加三帧局部 BA。用当前 RGB-D 点投影到前两张关键帧，双向光流和深度剔除错误，至少 24 条轨迹且覆盖 5 格。固定最旧姿态，对三维路标做分块消元，联合调整两个姿态。只有降损、两姿态位移和旋转各不超 20 mm 和 1° 且两姿态通过历史复核才提交。C5 修订历史跟踪窗口，建图使用当时发出的位姿，旧图保持不动。
- C6R、C6F、C6 使用同一 C5 修订时间和轨迹。C6R 仅搬动最新锚点出生的中心、方向及协方差。C6F 对多来源融合点按本次观测在均值中的权重修订中心。C6 回滚至该锚写入前重做关联和融合。[修订清单](../results/v3/track/fr1/revisions.csv)记录出生、混合来源及退役身份。每个高斯保存逻辑 ID、出生帧、子图号、局部坐标与方向、历次支持、最后可见时间、更新次数和计数置信度 n/(n+2)。每八个建图槽一个子图，局部坐标相对出生帧，置信度未经校准。仅可修订最近一次融合，原有查询保留旧版本。
- C7 以 C5 为输入，每 16 对检索旧视角。间隔至少 96 对，估计轨迹中间离开旧姿态超过 0.45 m 或 40°，ORB 取前四个候选，两张不同旧帧分别通过 SIFT、PnP 和深度验证且两估计相差不超过 35 mm 与 2° 才改当前及后续轨迹。不做离线全局图优化。也在无局部跟踪时尝试历史重定位。[逐提案](../results/v3/track/fr1/loops.csv)中 wrong 为已提交关联对参考的相对误差超过 10 cm 或 5°。该诊断未标注所有可能的真实重访，无法给出回环召回率。

## 从轨迹到地图

ATE 用 SE(3) 对齐，不调尺度。RPE 以相邻匹配时刻为单位。首帧 RMSE 用整条匹配轨迹，不限写图帧。地图按原协议在首帧坐标系以步长 4 初始化，后续每次增点上限 3072。同一查询下的所有有效深度为分母，未命中计错。每个策略独立融合，后续关联和点数可不同。

| 臂 | desk ATE cm | desk 首帧旋转 ° | xyz ATE cm | xyz 首帧旋转 ° |
|---|---:|---:|---:|---:|
| C0 | 7.26 | 5.64 | 6.83 | 3.87 |
| C1 | 8.29 | 9.05 | 5.00 | 4.24 |
| C2 | 7.07 | 6.69 | 5.11 | 2.80 |
| C3 | 5.93 | 5.38 | 5.65 | 2.57 |
| C3W | 7.25 | 5.63 | 6.83 | 3.86 |
| C4 | 6.35 | 5.69 | 6.71 | 4.14 |
| C5 | 5.76 | 5.56 | 5.07 | 1.90 |
| C7 | 4.16 | 5.10 | 3.90 | 2.81 |

C7 在 desk、xyz 分别有 14、7 次双视角修正。42 个已提交关联的相对参考误差均在上述容差内，但 desk 单步平移 RPE 从 C0 的 8.49 增至 9.96 mm。在单独的[遮掉局部位姿试验](../results/v3/track/fr1/probes.csv)中，desk 第 32、160 对不能恢复，第 320、400、480 对能给出解，首帧系平移仍差 11.31、10.39、5.65 cm。xyz 五次均有输出。控制试验不替换主轨。

| 末图 | 2 cm % | 5 cm % | 10 cm % | 过近 % | 未命中 % | 边缘 2 cm % | 全图 dB | 命中 L1 cm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| desk C0 | 26.77 | 59.99 | 79.91 | 15.39 | 1.46 | 12.74 | 12.35 | 9.39 |
| desk C3W | 27.95 | 60.17 | 79.87 | 15.27 | 1.45 | 12.30 | 12.37 | 9.29 |
| desk C5 | 24.33 | 57.66 | 78.43 | 17.62 | 1.25 | 11.99 | 12.71 | 9.77 |
| desk C7 | 21.88 | 52.42 | 77.58 | 20.19 | 0.76 | 10.48 | 13.06 | 10.74 |
| xyz C0 | 42.83 | 76.43 | 85.80 | 9.94 | 1.19 | 19.34 | 14.74 | 7.83 |
| xyz C3W | 42.89 | 76.68 | 85.87 | 9.91 | 1.17 | 19.21 | 14.76 | 7.82 |
| xyz C5 | 48.14 | 77.08 | 86.66 | 10.02 | 1.07 | 18.39 | 14.04 | 7.33 |
| xyz C7 | 48.55 | 80.19 | 88.08 | 10.02 | 0.60 | 18.18 | 14.31 | 6.51 |

C7 虽然两条 ATE 都降低，desk 的几何却更差，xyz 的边缘和 PSNR 也退化。C3W 在两条的 2 cm 略升，边缘均降。单项胜出不能确定整套系统优劣。C6R/F/重融合的 2 cm 在 desk 为 24.33/24.27/24.24%，xyz 为 48.14/48.33/48.26%。C5 只允许两条各 5、25 次改锚，这个窗口内的改锚没有消除轨迹与地图效果的分离。

## 为什么要拒绝局部低损失

[全部直连与局部复核](../results/v3/track/fr1/links.csv)中的第 32、160、320 对，比较从 i−8 到 i 的相对变换。C0 平移误差分别 25.01、24.60、29.90 mm，C1 增至 48.41、69.06、43.04 mm。C3 这三次拟合都能降损，条件数为 252、212、235，并未明显病态。前两次独立验证只有 2/12、3/11 格通过，第三次虽有 8/12 通过，但提议偏移 41.35 mm，超出 40 mm 上限。三次都回退。C5 第 160 对另找到 36 条 BA 轨迹，损失 0.760 降至 0.355，上一锚在历史图上的平均损失却增加 0.046，因而未改锚。第 320 对 C7 更换历史参照后，相对第 136 对只有 13.78 mm 误差，相对第 312 对却差 98.98 mm。跨段纠偏和局部连续性需要分开计分。

## 复跑

在含原始序列的 Linux 主机，先运行原有 v3_tum_run.sh，或按下列方式只跑传感器跟踪。参考目录假定为 work/v3/tum。运行前准备空输出目录。每条序列可以独立运行。首次对照的 desk C6 三臂使用 CPU，其余使用同源 CUDA。对 desk C6R 逐字段比对 28 行完全一致，见[复核](../results/v3/track/fr1/cpu_cuda.csv)。这是质量核对，不代表同耗时。

~~~bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for scene in desk xyz; do
    root=work/v3/tum/rgbd_dataset_freiburg1_$scene
    out=work/track/$scene
    python -B experiments/v3_tum_track.py "$root" --holdout 40 --folder "work/base/${scene}_40"
    python -B experiments/v3_tum_track.py "$root" --holdout 40 --keyframes 8 --folder "work/base/${scene}_kf"
    python -B experiments/v3_track.py "$root" --base "work/base/${scene}_40/track.csv" --folder "$out"
    python -B experiments/v3_track_loop.py "$root" --source "$out"
    python -B experiments/v3_track_score.py "$root" --source "$out" --base work/base --arms C7 C3W C5 C0
    device=cuda
    if [ "$scene" = desk ]; then device=cpu; fi
    python -B experiments/v3_track_anchor.py "$root" --source "$out" --device "$device"
done
python -B experiments/v3_track_anchor.py work/v3/tum/rgbd_dataset_freiburg1_desk --source work/track/desk --device cuda --arms C6R --output work/track/cross
python -B experiments/v3_track_report.py desk xyz --root work/v3/tum --base work/base --source work/track --output work/track/tables --crosscheck
python -B -m unittest discover -s tests -p 'test_v3_track*.py' -v
~~~

## fr1/desk2 的连续失跟和三帧恢复

同一办公室的第二次桌面拍摄。C0 在第 153 对的 57 个 PnP 内点重投影中位数为 1.519 px，超过原 1.5 px 上限，SIFT 也只有 14 个内点。它一直拿第 152 对作为最后一个参考，直到第 311 对才恢复。留出轨的第 153 至 310 对扣除 4 个查询，共 154 个传感器时刻失败，[八臂逐帧保留](../results/v3/track/desk2/failures.csv)。C3 至 C5 依赖上游 C0 的运动输入，无法补齐该段，C7 的旧视角双票也没有恢复其中任何帧。[原臂轨迹](../results/v3/track/desk2/trajectories.csv) · [回环拒绝](../results/v3/track/desk2/loops.csv) · [各臂地图](../results/v3/track/desk2/maps.csv)

在观察到失跟后增设 R0 开发臂。相邻配准与广域恢复都失败时，用最近两次已接受姿态做常速度外推，从最近两张图按步长 8 采样，沿用 C3 的分层 LM 与验收规则。第三张更早的传感器图只做验证。第 153 对有 6342 个对应、5939 个内点，12 格中 6 格通过，验证平均损失下降 0.01047。通过时才更新参考并继续原相邻估姿，不在中途读动捕。详见[恢复事件](../results/v3/track/desk2_recovery/events.csv)。

独立重跑的完整流 C0 接受 462/620、R0 接受 620/620，留出流分别 451/605、605/605。完整流 454 个共同参考时刻上 ATE 从 9.28 增至 9.62 cm。留出流 443 个共同参考时刻上 ATE 从 9.27 增至 9.49 cm。新恢复的 154 个时刻首帧坐标系平移和朝向 RMSE 为 10.78 cm、8.93°。**输出恢复不等于定位已经准确。** [共同、全部及新增支持](../results/v3/track/desk2_recovery/poses.csv)中的 added ATE 只对恢复段自行刚体对齐，首帧 RMSE 始终用整段原点。

R5 与 R7 分别在 R0 输出上运行 C5 和 C7。R0L 和 R5L 只写 C0 能接受的建图时刻，保留完整恢复后的估姿链。以下[末图](../results/v3/track/desk2_recovery/maps.csv)均为 15 张查询、3455590 个参考有效像素，[逐视角](../results/v3/track/desk2_recovery/views.csv)另含到达前。

| 臂 | 写图数 | 2 cm % | 5 cm % | 10 cm % | 过近 % | 未命中 % | 边缘 2 cm % | 全图 dB | 命中 L1 cm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C0 | 59 | 20.14 | 44.02 | 66.65 | 21.53 | 4.27 | 9.19 | 11.08 | 15.03 |
| R0L | 59 | 20.31 | 42.57 | 64.33 | 17.31 | 4.82 | 9.91 | 11.52 | 14.30 |
| R5L | 59 | 21.95 | 45.50 | 66.60 | 13.96 | 5.14 | 9.43 | 11.38 | 13.89 |
| R0 | 78 | 23.24 | 46.60 | 68.59 | 18.52 | 1.79 | 10.09 | 11.61 | 13.80 |
| R5 | 78 | 25.03 | 49.27 | 71.01 | 15.25 | 1.93 | 9.96 | 11.50 | 13.40 |
| R7 | 78 | 19.03 | 43.86 | 70.06 | 22.58 | 1.61 | 9.46 | 11.66 | 14.38 |

在同一 59 张下 R5L 改善了 2 cm 和过近，但未命中变多。允许额外 19 张写入后 R5 增至 237159 点，R5L 为 180784 点，C0 为 178618 点。覆盖收益包含新增算量。R7 的共同支持 ATE 为 7.38 cm，末图 2 cm 却低于 C0。这里没有独立新空间确认或等耗时优胜的证据。

复跑时先按前段协议生成原 C 系列，文件夹名将 desk 换成 1_desk2，另跑 C0 完整流。下例的恢复轨和完整流各自初始化。完整流禁止用于留出建图。

~~~bash
seq=1_desk2
root=work/v3/tum/rgbd_dataset_freiburg$seq
out=work/track/recovery/$seq
python -B experiments/v3_tum_track.py "$root" --holdout 0 --folder "work/base/${seq}_0"
python -B experiments/v3_track_report.py "$seq" --root work/v3/tum --source work/track --base work/base --output work/track/desk2_base
python -B experiments/v3_track_recover.py "$root" --folder "$out/R0"
python -B experiments/v3_track_recover.py "$root" --holdout 0 --folder "$out/full"
python -B experiments/v3_track.py "$root" --base "$out/R0/track.csv" --folder "$out" --arms C5
python -B experiments/v3_track_loop.py "$root" --source "$out"
python -B experiments/v3_track_recovery_map.py "$root" --source "$out" --base "work/base/${seq}_40/track.csv" --arms R0 R5 R7 R0L R5L
python -B experiments/v3_track_recovery_report.py "$seq" --root work/v3/tum --source work/track --base work/base --output work/track/desk2_restore
~~~

## fr1/room 的真实重访、图优化与时序

[完整留出轨](../results/v3/track/room/trajectories.csv)的 1319 个传感器时刻均有输出。C0、C1、C2、C3、C4、C5、C7 的 ATE 分别 26.25、38.47、23.28、25.08、25.95、24.79、21.89 cm。C7 把相邻匹配平移 RPE 从 6.28 增至 14.88 mm。R0 的备用逻辑在这段没有触发，留出轨与 C0 的输出文件逐字节一致。

[重访证据](../results/v3/track/graph/revisit.csv)在轨迹封存后用动捕核验。第一次双票出现在第 1104 对，旧锚 136 与 144。相对第 136 对，间隔 32.57 s，过程中最远离开 2.158 m，回到距原机位 0.227 m 处，方向仍差 35.25°。C7 相对该旧锚的误差从 41.92 cm / 21.70° 降至 2.11 cm / 1.15°。本段有 12 个双票时刻，24 个支持约束在参考下均未超 10 cm 或 5°。[未通过的候选](../results/v3/track/room/loops.csv)保留。对局部运动的直接修正没有同步搬动历史图。

增加两种图优化对照，均固定 C5 建图关键帧间相对运动，以及 C7 每次已通过的两个支持视角。回环边取已融合的 C7 投票姿态相对两个旧锚的变换，两个半权重因子共享一次投票结果。没有假设两次证据统计独立。固定第一帧，优化其他关键帧六维右增量。局部边平移与旋转尺度分别为 15 mm、1°，回环边增至两倍，并对六维归一化残差平方和 q 用 9 log(1+q/9) 鲁棒损失。稀疏法方程最多进行 12 次试步。解析雅可比对中心差分逐列核验。尺度是开发参数，未做噪声校准。

- C7G 只在整段结束后做一次[全图求解](../results/v3/track/graph/solver.csv)并重融合，只提供[末图](../results/v3/track/graph/maps.csv)。此处[ATE](../results/v3/track/graph/poses.csv)只算有动捕的建图关键帧。
- C7P 每次双票到达时只在已经观测到的图上优化、重新融合该前缀。两次双票之间延续当前已修订关键帧和 C5 的后续相对运动。[逐次修订](../results/v3/track/graph/updates.csv)记录算量。[前缀与末图](../results/v3/track/graph/prefix.csv)和[逐查询](../results/v3/track/graph/prefix_views.csv)使用原数据时序。本实验不模拟入队拥塞或真实交付截止。C7P 在每段第一次回环前逐项校验与 C5 的到达前评分一致。

| 输入 | C5 / C7 / C7G 关键帧 ATE cm | C7P 修订次数 | 额外重融合帧数 | C7P 到达前 / 末图 2 cm % | 末图过近 % |
|---|---:|---:|---:|---:|---:|
| desk | 5.74 / 4.01 / 3.46 | 14 | 760 | 22.96 / 17.61 | 22.97 |
| xyz | 5.10 / 3.86 / 3.80 | 7 | 322 | 50.96 / 48.53 | 10.35 |
| desk2 原 C0 支持 | 9.66 / 8.18 / 6.96 | 3 | 155 | 21.43 / 18.63 | 21.78 |
| desk2 恢复支持 | 10.06 / 7.21 / 6.74 | 7 | 368 | 23.19 / 18.87 | 24.45 |
| room | 24.84 / 21.99 / 10.02 | 12 | 1868 | 7.93 / 11.98 | 42.09 |

C7P 与 C7G 的五组终图正确计数一致，部分浮点误差和相差末位，未宣称相同位级状态。room 的 [C7 末图](../results/v3/track/room/maps.csv)为 8.88 / 20.30 / 31.53%，C7P 为 11.98 / 28.02 / 43.90%，按 2、5、10 cm 列示。第一次回环前已完成 27/33 个查询，C7P 的到达前 2 cm 只有 7.93%，低于 C7 的 8.29%。首次重放 139 张在并发开发机上花费 3.61 秒，未计前端、成图发布和消费者渲染。不能把这种全前缀重放当作嵌入式实时结果。

## 固定末图，仅改离线评估坐标系

用三种坐标系重渲染同一张冻结末图，逐项验证原首帧评分和地图指纹不变。first 固定第一帧。centres 以有参考的建图关键帧中心做无尺度刚体最小二乘。orientations 先取各关键帧姿态相对旋转的弦距均值，再按中心均值定平移。只将变换的逆作用于离线查询相机。拟合不读查询，只使用建图相机和动捕对应，不能作为在线得分。[对照](../results/v3/track/graph/gauge.csv) · [逐视角](../results/v3/track/graph/gauge_views.csv)

| 末图 2 cm % | 首帧 | 中心对齐 | 朝向均值对齐 |
|---|---:|---:|---:|
| desk C0 | 26.77 | 34.81 | 25.88 |
| desk C5 | 24.33 | 40.61 | 35.86 |
| desk C7 | 21.88 | 51.08 | 50.92 |
| desk C7G | 17.61 | 48.93 | 46.06 |
| xyz C0 | 42.83 | 10.10 | 5.07 |
| xyz C5 | 48.14 | 24.56 | 6.82 |
| xyz C7 | 48.55 | 29.98 | 50.00 |
| xyz C7G | 48.53 | 32.51 | 51.11 |

desk 上仅改评分坐标就能令 C0 与 C7 排序反转，表明首次建图锚与整段对齐之间的偏差足以改变判断。xyz 上降低中心误差可能增加朝向误差，例如 C7 的关键帧中心 RMSE 从 8.03 降至 3.86 cm，旋转 RMSE 从 2.81 增至 4.80°。结果不能证明坐标偏差解释所有错误，更不能挑选有利的对齐方式替代既定首帧评测。

### 复跑图优化

按前述协议取得 desk、xyz、1_desk2、1_room 和 recovery/1_desk2 五份 C5/C7 对照后运行。1_room 的输入目录以 rgbd_dataset_freiburg1_room 结尾。恢复轨的子目录 C5 和 C7 分别表示 R5 和 R7。C7G 不包含 C7 在原 C5 失跟期间独立恢复的帧。

~~~bash
for key in desk xyz 1_desk2 1_room recovery/1_desk2; do
    seq=${key##*/}
    if [ "$key" = desk ] || [ "$key" = xyz ]; then seq=1_$key; fi
    root=work/v3/tum/rgbd_dataset_freiburg$seq
    out=work/track/$key
    python -B experiments/v3_track_graph.py "$root" --source "$out"
    python -B experiments/v3_track_prefix.py "$root" --source "$out"
    if [ "$key" = desk ] || [ "$key" = xyz ]; then
        python -B experiments/v3_track_gauge.py "$root" --source "$out" --base work/base/${key}_40/track.csv
    fi
done
python -B experiments/v3_track_report.py 1_room --root work/v3/tum --source work/track --base work/base --output work/track/room_table
python -B experiments/v3_track_graph_report.py desk xyz 1_desk2 recovery/1_desk2 1_room --root work/v3/tum --source work/track --output work/track/graph_table --prefix
~~~

## C7D 直接双向 RGB-D 约束

C7D 继续保留 C5 的关键帧时间边，以独立的双向特征配准替代 C7G 的投票边。每个到达的建图帧从前三张和更早的至多三张 ORB 共视候选中建立约束。SIFT 双向比值筛选后分别向两侧求 PnP，取共同内点精修，覆盖至少 4 个图像格，双向解差不超过 40 mm 和 2°。两向解取局部中点，回投影中值和三维对应距离中值分别不超过 1.5 px、40 mm。保留所有[尝试及失败](../results/v3/track/direct/links.csv)。沿用 C7G 的鲁棒图求解器，每条新约束按半权计入。整段结束后才求解并重融合，只有末图，没有在线交付。

| 输入 | 接受 / 尝试 | 关键帧 ATE cm | 2 cm % | 5 cm % | 10 cm % | 过近 % | 未命中 % | 全图 dB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| desk | 130 / 372 | 3.17 | 19.25 | 52.97 | 78.16 | 20.04 | 0.66 | 13.17 |
| xyz | 457 / 573 | 1.88 | 69.55 | 82.05 | 88.26 | 11.25 | 0.17 | 17.00 |
| desk2 原 C0 支持 | 57 / 314 | 6.67 | 17.83 | 41.17 | 65.80 | 24.18 | 4.84 | 11.39 |
| desk2 恢复支持 | 86 / 421 | 6.55 | 18.80 | 42.73 | 67.54 | 25.94 | 1.62 | 11.53 |
| room | 325 / 962 | 9.97 | 13.64 | 31.45 | 49.11 | 44.77 | 2.64 | 11.19 |

[轨迹](../results/v3/track/direct/poses.csv) · [末图](../results/v3/track/direct/maps.csv) · [逐查询](../results/v3/track/direct/views.csv)

xyz 的 110115 个高斯以首帧坐标评分，边缘 2 cm 为 29.42%，命中 L1 为 5.99 cm。与 C0 比，几何细节和颜色均有改善，过近率仍从 9.94% 增至 11.25%。desk 也降低了轨迹误差，末图 2 cm 却低于 C0 的 26.77%。room 的细节好于 C7G，过近率高于 C7G。不能由此主张可跨空间稳定受益。对五份 C5 输入分别运行 python -B experiments/v3_track_pair.py "$root" --source "$out"，再运行 python -B experiments/v3_track_pair_report.py desk xyz 1_desk2 recovery/1_desk2 1_room --source work/track --output work/track/direct_table 核对直接约束数与 C7G 查询分母。

## fr3/long_office_household 的缺测与共同支持

TUM 官方长办公室共有 2488 对，62 个查询，2426 个传感器时刻。视频第一次生成因第 0 对无动捕而失败，复核确认[第 0、1 对均无参考](../results/v3/track/office/common/without_reference.csv)。此前试算首帧误差仅对参考重置了原点，估计仍取第 0 对坐标。已改为两边都相对首个共同有效时刻，即此序列第 2 对。重新运行 C7，修订前后预测轨迹文件逐字节一致，改动只影响离线读数。第 0、1 对仍进入前端，不臆造参考。

[共同的 2423 个参考时刻](../results/v3/track/office/common/paired.csv)上 C0/C1/C2/C3/C3W/C4/C5/C7 的 ATE 分别为 37.98/9.72/9.45/25.13/37.98/31.39/22.43/9.82 cm。C2 仍优于 C7。C7 相邻匹配平移 RPE 为 8.97 mm，C2 为 4.81 mm。[第 1212 对](../results/v3/track/office/failures.csv)原配准被拒绝，C7 从第 1208、1200 对的几何约束中恢复，分别相对参考差 21.62、21.45 mm，因此 C7 输出 2426/2426，另外七臂均为 2425/2426。C7 共 44 个通过的旧视角双票时刻，另有这次短间隔恢复。90 条[支持约束](../results/v3/track/office/loops.csv)中的 87 条有参考，均没有超出 10 cm 或 5°。另三条使用第 0 对旧锚，无法判断误差。

用原传感器轨和 C3、C4、C5、C3W、C7 的脚本分别封存轨迹后，命令如下。3_long_office_household 为目录后缀，实际目录名为 rgbd_dataset_freiburg3_long_office_household。

~~~bash
python -B experiments/v3_track_report.py 3_long_office_household --root work/v3/tum --base work/base --source work/track --output work/track/office_table
python -B experiments/v3_track_common.py 3_long_office_household --root work/v3/tum --base work/base --source work/track --output work/track/office_common
~~~

## 本地视频

离线回放呈现配对 RGB、配准深度、轨迹和关键帧、C6 高斯中心俯视图。白线为参考，蓝色为 C0，橙色为 C7，在 desk2 上改为 R0，desk 同时有粉色 C1。C6 独立使用 C5 的历史姿态修订清单逐帧回滚重融合。高斯颜色按每 64 个配对时刻所属分组循环，二维投影使用相机运动范围加固定余量裁剪，右侧点数为完整地图。四段 fr1 的 C6 终态全部核对既有地图指纹。fr3 在视频生成时重新运行 C6，未单独计入地图评分主表。查询图像和动捕仅供显示，遇到失跟保留原时刻和空白轨迹。

[逐片校验](../results/v3/track/media.csv)记录本地 H.264 文件的完整解码计数。普通回放每秒显示 30 对，画面时钟标注原始时间差，播放速度不代表程序吞吐。慢放片每秒 8 对，依次展示 desk 第 32、160、320 对，desk2 第 153 对失跟和第 311 对重捕，room 第 1104 对重访。每个位置取前后各 20 对，共 246 帧，30.75 秒。视频和字体只留本地。

~~~bash
font=work/fonts/wqy-zenhei.ttc
films=work/videos/tracking
for seq in 1_desk 1_desk2 1_room 1_xyz 3_long_office_household; do
    key=$seq
    if [ "$seq" = 1_desk ] || [ "$seq" = 1_xyz ]; then key=${seq#1_}; fi
    python -B experiments/v3_track_video.py work/v3/tum/rgbd_dataset_freiburg$seq --base work/base --source work/track/$key --font "$font" --output "$films/fr$seq.mp4"
done
python -B experiments/v3_track_clips.py "$films" --output "$films/fr1_events.mp4"
python -B experiments/v3_track_media.py 1_desk 1_desk2 1_room 1_xyz 1_events 3_long_office_household --root work/v3/tum --source work/track --films "$films" --output work/track/media.csv
~~~

视频脚本需要 Pillow、OpenCV、FFmpeg、ffprobe、DejaVu Sans 与可用的中文 TrueType 字体。此处使用 fonts-wqy-zenhei 0.9.45-8 中的 wqy-zenhei.ttc。参数 --font 指向本地字体。

## fr2/xyz 与动捕重复时间戳

原版解析器遇到重复动捕时间戳停止。复查发现 8 组、16 条，按同一时间的首末记录比较，平移差 0.10 至 0.6633 mm，转角差 0.0089 至 0.3704°。[冲突明细](../results/v3/track/fr2_xyz/references/repeats.csv)只记行号和差量。传感器解析仍禁止重复时间戳。动捕参考使用 reference_rows 排除全部歧义行，保留其余 36804 个时间。对比取第一条、取最后一条、整组排除，原 3615 对全流和 3525 对留出流均无一选择这些重复戳。[重新关联](../results/v3/track/fr2_xyz/references/sensitivity.csv)后参考身份改变、增加和丢失都为零。90 张查询和 452 张建图帧按全流配对后取子集，均无变化。

[轨迹结果](../results/v3/track/fr2_xyz/common/paired.csv)使用共同 3525 个参考时刻。C0、C1、C2、C3、C3W、C4、C5、C7 的 ATE 分别为 2.809、1.536、1.536、2.804、2.807、2.297、1.595、1.425 cm。C7 提交 53 次旧锚双票，106 个支持约束全部可对参考评估，未超 10 cm / 5°。C7 的单步平移 RPE 为 1.84 mm，C0 为 1.60 mm。C5 的 BA 接受 386 次，低冲突序列中的 C1 和 C2 仍是有竞争力的简单对照。

在前段相同批处理下把场景名换成 2_xyz，另运行 python -B experiments/v3_track_stamps.py 2_xyz --root work/v3/tum --output work/track/xyz_stamps。对比重复戳只改变离线可用的参考集合，保留 RGB-D 输入和原轨迹文件。测试还包括删除一条歧义参考后有其他参考可用，以及重新配对时确实失去参考的情形。

## C7D 的累计误差与额外计算

对四段 fr1 的五批输入，从封存 C5 轨迹重算 C7D。五批优化后轨迹与前轮逐元素相同，C5 和 C7D 的原生渲染逐查询 2/5/10 cm、过近、未命中及有效分母也都一致。在同一冻结地图上增加[投影导数限幅](V3_MAP.md)读出，核对渲染前后地图指纹。对每批使用共同的可评分建图时刻。表中累计平移为各时刻在第一有效写图帧坐标下的位置误差范数之和，累计转角同理。末时刻误差单独列出，跨序列不能把误差和直接比较为精度。另存[逐帧误差](../results/v3/track/direct_cost/frames.csv)和[相邻误差和](../results/v3/track/direct_cost/poses.csv)。

| 输入 | 累计平移 m C5 → C7D | 累计转角 ° | 末位置误差 cm | 限幅 2 cm % | 限幅命中 L1 cm |
|---|---:|---:|---:|---:|---:|
| desk | 8.06 → 5.56 | 376 → 282 | 11.8 → 6.3 | 24.55 → 19.30 | 9.7 → 10.5 |
| xyz | 9.07 → 2.33 | 164 → 113 | 14.2 → 3.0 | 48.14 → 69.55 | 7.3 → 6.0 |
| desk2 | 9.18 → 8.81 | 296 → 408 | 21.6 → 15.1 | 22.96 → 17.87 | 14.2 → 14.7 |
| desk2 恢复 | 11.27 → 11.41 | 465 → 620 | 23.2 → 15.1 | 25.00 → 18.85 | 13.4 → 14.9 |
| room | 62.52 → 20.28 | 2875 → 612 | 32.1 → 11.9 | 8.99 → 14.37 | 35.9 → 18.5 |

[地图汇总](../results/v3/track/direct_cost/maps.csv)保留同一渲染器下各臂的命中分母、绝对深度误差总和、RGB 平方误差总和以及其他指标。[逐查询](../results/v3/track/direct_cost/views.csv)保留原投影和限幅。room 的 C7D 从原投影 13.64% 变为限幅 14.37%，相同限幅的 C5 为 8.99%。不能将读出改变带来的增益归给轨迹更新。

| 输入 | C5 已有姿态单遍融合 s | C7D 额外尾处理 s | 其中图求解 s | 其中重融合 s | C7D 单次重融合 P95 ms |
|---|---:|---:|---:|---:|---:|
| desk | 1.52 | 19.30 | 0.27 | 1.47 | 30.9 |
| xyz | 1.99 | 29.67 | 0.55 | 1.73 | 21.7 |
| desk2 | 1.07 | 13.87 | 0.17 | 1.06 | 28.9 |
| desk2 恢复 | 1.74 | 19.16 | 0.28 | 1.69 | 36.7 |
| room | 5.56 | 56.61 | 0.89 | 5.43 | 58.9 |

[分项时间](../results/v3/track/direct_cost/cost.csv)和[单帧读数](../results/v3/track/direct_cost/timing.csv)来自 D54 并发开发，每批一次。C5 一列在缓存的低分辨率 RGB-D 上做一次 SeedMap 融合。C7D 尾处理为额外读取关键帧、解码、特征提取、检索、双向验证、求解和从空图重融合的实测时间相加。不含既有 C5 估姿、导出、队列等待和消费者渲染。P95 是重融合各帧的分位数。不是整机实时性或独占时延实测。主要成本在前端重取证，不能用不足 1 秒的图求解时间代表末端处理。

沿用前段五份输入，各运行 python -B experiments/v3_track_cost.py "$root" --source "$out" --output "$out/timed"，再执行 python -B experiments/v3_track_cost_report.py desk xyz 1_desk2 recovery/1_desk2 1_room --source work/track --output work/track/cost_table。测试检查删去最初几帧参考时的原点及未匹配支持。

## fr3 长办公室的投影饱和与直接约束

此处只比较 C5 和 C7D 的终图。两者各写 311 张，310 张有参考。第 0、1 对缺动捕，**第 8 对为首个有参考的写图时刻**。各自将估计轨迹和参考轨迹对齐到该时刻，用这一组固定变换评价 62 个查询。前面以第 2 对为原点的逐传感器轨迹另列。两种读出共享每臂的地图和相机，绝不把参考送入估姿和融合。

C7D 的[直接相对约束](../results/v3/track/office_cost/links.csv)通过 1624/1845 条。[关键帧](../results/v3/track/office_cost/poses.csv) ATE 从 C5 的 22.38 cm 降至 2.27 cm，首个有效写图时刻坐标系下平移 RMSE 从 40.89 降至 5.13 cm，末位置误差从 62.73 降至 0.89 cm。按共同关键帧累计位置误差 102.88 → 14.38 m，末时刻朝向误差 18.70 → 0.25°。

| 臂与读出 | 高斯数 | 2 cm % | 5 cm % | 10 cm % | 过近 % | 未命中 % | PSNR dB | 命中 L1 cm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C5 原投影 | 611130 | 0 | 0 | 0 | 100 | 0 | 10.58 | 190.03 |
| C7D 原投影 | 577593 | 0 | 0 | 0 | 100 | 0 | 10.56 | 190.02 |
| C5 限幅 | 611130 | 5.78 | 14.74 | 29.84 | 66.49 | 0.48 | 12.25 | 41.95 |
| C7D 限幅 | 577593 | 24.31 | 55.64 | 73.41 | 25.92 | 0.10 | 15.13 | 17.56 |

[汇总](../results/v3/track/office_cost/maps.csv)与[逐视角](../results/v3/track/office_cost/views.csv)共用 15863132 个参考有效像素。原投影两臂的 62 个查询全部被过近表面占满。只在限幅条件下才看出 C7D 的细节和颜色改善，即便如此仍有 25.92% 过近。该段未提供同板成本优势。[并发开发记录](../results/v3/track/office_cost/cost.csv)中一次 C7D 额外尾处理共 156.66 秒，含读入和解码 4.75、特征 27.63、检索 75.23、双向验证 30.16、图求解 3.16、重融合 15.73 秒。此处第一次运行，没有前轮封存 C7D 可做逐姿态比较，表内 sealed 为 0。

~~~bash
scene=3_long_office_household
python -B experiments/v3_track_cost.py work/v3/tum/rgbd_dataset_freiburg$scene --source work/track/$scene --output work/track/$scene/timed
python -B experiments/v3_track_cost_report.py "$scene" --source work/track --output work/track/office_cost
~~~

## 轨迹队列与断点

[独立场景队列](../experiments/v3_track_queue.py)从已封存的 C0 留出轨迹开始，按场景分配进程，C5 应先于 C7。超时时长不决定成败。每次新尝试保留单独目录和日志，程序异常或轨迹验证失败时默认再试一次。验收时间戳、位姿刚体性、失跟数、关键帧事件、BA 修订和回环计数后发布。已完成的分支通过对应输入轨迹、各索引文件、相关实现和输出 CSV 的摘要验证后复用。摘要未逐张覆盖 PNG，原始归档需另行核验。恢复粒度为完整分支，中途失败的单条轨迹需要从该分支第一帧开始重新计算。旧任务用 --audit 做只读结构检查，不补造历史来源。

[真实恢复检查](../results/v3/track/restart.csv)在新目录重算 desk C3，随后同参数再次请求。第一次完成一次重放，第二次复用且未启动工作进程，两次轨迹与原始 559 行输出的 SHA-256 均相同。单测另注入启动失败，验证保留失败记录、第二次成功以及输入和输出变化后的拒绝。

~~~bash
for n in 1 2; do
    python -B experiments/v3_track_queue.py desk --root work/v3/tum --base work/base --source work/track/proof --arms C3 --output "work/track/check_$n.csv"
    cmp work/track/desk/C3/track.csv work/track/proof/desk/C3/track.csv
done
python -B experiments/v3_track_queue.py desk xyz 1_desk2 1_room 2_xyz 3_long_office_household --root work/v3/tum --base work/base --source work/track --audit --output work/track/audit.csv
~~~

## 七条 TUM 轨迹的共同分母

七条序列按冻结的 20 ms 配对和每 40 对留 1 对重放。所有 RGB-D 轨迹只使用非查询传感器。先在每段分别取八个跟踪臂与动捕的时刻交集，再对每段分别做一次刚体对齐。各序列误差等权平均，另保留每臂输出数，失跟不补零。C6 只改 C5 的地图，故不重复计作一条不同的轨迹。单独探索的 R0 恢复轨未替换 C0。

fr2/desk 的 2893 对中，动捕只匹配到 2223 对。2821 个传感器时刻中有 2169 个参考，362 个建图槽中有 275 个参考，72 个留出查询中有 54 个参考。第 279、479、519、719、759、799、839、919、959、999、1039、1079、1119、1159、1199、1239、1279、1319 对缺失参考。[查询清单](../results/v3/track/seven/queries.csv)保留这些占位和 missing_reference 状态。视频保留每个时刻，动捕缺口不连线。唯一重复动捕戳的两条记录相差 1.1705 mm 和 0.6122°，整组排除后原参考配对的变化数为零，见[时间戳核对](../results/v3/track/fr2_desk/references/sensitivity.csv)。

复跑时补齐最后一段 2_desk 的八臂轨迹、参考重复核验和单段报告。七序列汇总程序会校验每个序列是否有相同的比较时刻数和原点。[逐序列](../results/v3/track/seven/paired.csv)和[均值](../results/v3/track/seven/macro.csv)均只对应上述共同分母。lower 和 higher 列按逐段相对 C0 的误差方向计数，绝对差不超过 10⁻¹⁰ 视为相同。RPE 取时刻交集中的相邻项，两个时刻间可能有被留出、失跟或缺参考的间隙。C3W 的位姿列为写图视角，发送给下一帧的姿态保留在工作目录。

| 跟踪臂 | 接受数 / 12028 | 等权 ATE cm | 起点相对平移 RMSE cm | 起点相对旋转 RMSE ° | 相邻有效平移 RPE mm | ATE 低于 C0 的序列数 |
|---|---:|---:|---:|---:|---:|---:|
| C0 | 11873 | 19.38 | 35.25 | 11.52 | 5.34 | — |
| C1 | 11873 | 11.50 | 21.03 | 7.80 | 8.06 | 5 |
| C2 | 11873 | 9.63 | 15.88 | 5.94 | 5.80 | 7 |
| C3 | 11873 | 15.86 | 28.44 | 9.17 | 5.57 | 6 |
| C3W | 11873 | 19.38 | 35.24 | 11.52 | 5.76 | 3 |
| C4 | 11873 | 17.71 | 31.36 | 10.18 | 5.52 | 6 |
| C5 | 11873 | 15.05 | 26.93 | 8.68 | 5.59 | 6 |
| C7 | 11874 | 11.62 | 20.23 | 6.82 | 8.39 | 7 |

总计 12333 个 RGB-D 对，保留 305 行查询，其中有参考 287 行。12028 个非查询输入中的 11209 个时刻有共同有效位姿与参考。C2 在这批等权 ATE 最低，C0 的相邻有效平移、旋转 RPE 在七段全部低于其余七臂。C2 使用早期 desk、xyz 开发观察制定的冲突门槛，没有独立确认意义。七段涉及重复物理空间，不可视为七次独立泛化。轨迹均值也不直接代表建图质量。

[按触发条件拆解](../results/v3/track/seven/decisions.csv)比较每个关键帧相对上一接受关键帧的局部运动。C2 拒绝的 C1 直连，在 desk 有 7/7 个平移误差比原相邻链更大，在 room 有 26/35 个更大。fr1/xyz 却有 2/3 个被拒直连更准确，fr2/desk 有 6/8 个更准确。C3 通过独立图复核的 desk 修正有 12/20 个平移改善，fr2/desk 只在可评分的 68/118 个中有 36 个改善。触发分层是条件统计，不能用已接受约束推断拒绝部分的质量。

[fr2/desk](../results/v3/track/fr2_desk/trajectories.csv) 的 2821 个非查询输入各臂均输出，2169 个可评分。C0/C1/C2/C3/C4/C5/C7 的 ATE 分别为 45.27、9.91、12.24、36.78、41.77、36.07、31.93 cm。C7 的 33 个双票事件共 66 条关联，只有 25 条具备两个端点的动捕参考。其余 41 条不计为通过。缺测是这条轨迹上判断回环精度的重要限制。

~~~bash
python -B experiments/v3_track_report.py 2_desk --root work/v3/tum --base work/base --source work/track --output work/track/fr2_desk_table
python -B experiments/v3_track_common.py 2_desk --root work/v3/tum --base work/base --source work/track --output work/track/fr2_desk_common
python -B experiments/v3_track_stamps.py 2_desk --root work/v3/tum --output work/track/desk_stamps
python -B experiments/v3_track_all.py --root work/v3/tum --base work/base --source work/track --output work/track/seven
~~~

最后一条命令由冻结轨迹重算共同分母和查询时刻，从当前仓库的逐场景 links.csv 读取已封存触发判据。用 --receipts 指向等结构目录可复算其他批次。独立数据集对照和提交实时性不在此表范围内。

### fr2 视频验收

[fr2 原片检查](../results/v3/track/fr2_media.csv)记录两条序列完整时间轴，包括查询及无参考时刻。fr2/xyz 共 3615 帧，C6 重放 452 个建图槽。fr2/desk 共 2893 帧，重放 362 个建图槽。配准轨迹、C5 的延迟改锚和可视化用图严格分离。所有影像都只存放在工作目录。运行时将前段视频循环的场景名设为 2_xyz 和 2_desk，核验命令如下。

~~~bash
python -B experiments/v3_track_media.py 2_xyz 2_desk --root work/v3/tum --source work/track --films work/videos/tracking --output work/track/fr2_media.csv
~~~

留在工作站的长片查看版由原片等比压缩至 1024×720，帧数和播放速率不变。原始 1280×900 数值核验记录均指服务器文件。六个事件窗口慢放来自 fr1，未混入其他空间。
