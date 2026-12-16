# 第二阶段实测　因果跟踪、回环与有限历史修订

2026-12-16 北京时间 · [现行规划](IROS_SYSTEM.md) · [第一阶段对照](V3_TRACK.md) · [在线前端](../src/splatgain/v3b_track.py)

## 在线接口

Frontend.push(i, frame) 每次只接收一份按序到达的 SensorFrame。调用方跳过每 40 对中的留出查询，按原始配对号 i 决定映射时刻。返回当时的写图相机 T_wc、此前已被写入的关键帧号到新绝对相机的字典、当前事件记录。相机缺失保留时刻，拒绝的包不替换参考。先应用历史修订，再融合本次观测。Frontend.last_carry 保存后续里程计实际使用的相机。attach_map 只借用下一次 push 前已冻结的 SeedMap，消费后清空引用。地图点、参考姿态、未来视角没有通过旧轨迹文件进入前端。

| 模式 | 实际权限 |
|---|---|
| C0 | 原相邻光流、PnP、稠密配准和短间隔 SIFT 恢复 |
| C2 | C0 加每 8 对一次直接关键帧配准，直连与相邻链相差超过 20 mm 或 1° 时回退 |
| R0 | 在 C0 两次失败后，以最近两帧常速度预测做鲁棒 RGB-D 配准，第三张独立历史图只做验收 |
| write | C2 加 R0 和多区域窗口，修改本次写图相机，下一时刻仍接原相邻运动 |
| window | 同一窗口改动同时传给里程计，三视图局部 BA 可修订上次写图姿态 |
| full | window 加双向特征票、旧锚重定位、有限历史的增量图优化 |

旧图对照使用已冻结的可见高斯中心和颜色，独立验证图始终排除在本轮拟合之外。窗口按已投影深度的共视比例选择至多三份关键帧观测，以金字塔灰度和点面几何做鲁棒配准。历史图、分区、谱和冲突条件沿用前阶段。该验证和前端共享传感器历史，不是独立真值。

full 每 16 对检索一次，采用 ORB 粗排、SIFT 双向匹配、两向 PnP 和三维深度一致性。回环来源必须早于活动窗口，至少间隔 96 对，期间估计轨迹离开旧锚超过 0.45 m 或 40°。两张不同旧图给出的相机必须相差不超过 35 mm 和 2°，各自相对先验不超过 0.45 m 和 30°。两个旧锚已冻结，两份各半权重的观测参与同一增量求解。固定活动窗口最旧相机，保留尚在窗口中的回环因子和时间边，最多做 8 次稀疏阻尼试步。总目标和对本次两张旧图的联合位姿残差都需下降，提交还受位移及转角上限约束。失跟期间可单独进行近距离归档重定位，不把短距恢复记为离开后回环。

历史特征队列最多 160 张，滑动窗口最多 16 个已写关键帧，最旧一张作固定边界，另保留不超过八份降采样点、两张局部 BA 关键帧和三张近期传感器观测。历史活动区域按配对年龄限制，最老的可修订位姿距当前不超过 120 对。历史点随其源相机变换，未改动的旧锚保持原位。图优化不重写过去已交付的相机。这里的缓存限制只针对前端；实验失败清单和逐时刻输出另存。

## 首次全流程前端重放

TUM fr1 四段同属开发空间。D54 每段独立进程，两个场景并发，单线程 CPU、nice 19。未接旧地图，未使用显卡。C0、C2、C7 读取第一阶段已封存的非查询轨迹作为对照，full 从相机流独立运行。对每段取四臂均有输出和动捕的交集，分别进行 SE(3) 对齐。C7 指前一阶段的旧视角双票，未对历史锚建增量图。下表与[逐传感器结果](../results/v3b/track/first/issued.csv)、[建图关键帧](../results/v3b/track/first/anchors.csv)对应。附表 available 使用每臂自身有效时刻，common 使用共同参考。

| 序列 | 共同参考数 | 发出时 ATE cm C0 / C2 / C7 / full | full 相邻有效平移 RPE mm | full 建图关键帧 ATE cm 发出 → 最终修订 |
|---|---:|---:|---:|---:|
| desk | 559 | 7.26 / 7.07 / 4.16 / 4.39 | 10.49 | 4.18 → 3.05 |
| xyz | 771 | 6.83 / 5.11 / 3.90 / 4.29 | 6.10 | 4.24 → 3.89 |
| desk2 | 443 | 9.27 / 8.74 / 8.21 / 8.16 | 10.08 | 8.19 → 8.08 |
| room | 1319 | 26.25 / 23.28 / 21.89 / 18.93 | 9.56 | 18.94 → 17.99 |

full 相对 C2 在四段的 ATE 都降低，相邻有效平移 RPE 都上升。相对 C7 有两段 ATE 改善、两段退化。desk2 第 153 对再次触发 R0，full 接受 605/605，原有 C0、C2、C7 仅 451/605，三臂的 462 条[缺失记录](../results/v3b/track/first/failures.csv)包含相同的 154 个时刻。full 在 597 个有参考时刻的自身 ATE 为 8.35 cm，不能混作共同 443 个时刻的 8.16 cm。

[419 条绝对修订](../results/v3b/track/first/changes.csv)按发出顺序核对每个旧锚的先前版本、队列年龄及范围，全部回放后与末态相机逐元素相同。这些记录会重复涉及同一帧。desk 的 98 条修订有 37 条让首帧系下的位置误差降低，61 条反而更大。xyz 的 89 条中平移改善 71 条，转角只改善 39 条。room 的 14 次增量回环和 6 次 BA 共修改 53 个不同锚，产生 213 条实际修订。第一次回环发生在第 1056 对。[回环候选](../results/v3b/track/first/loops.csv)与[关键帧和异常事件](../results/v3b/track/first/events.csv)保留拒绝原因。[运行表](../results/v3b/track/first/runs.csv)的 push P95 为 344 至 392 ms，未含读取、历史地图重放和渲染。只反映并发开发时的负担，尚不构成实时交付证据。这里没有从位姿变化推断地图质量。

~~~bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for seq in 1_desk 1_xyz 1_desk2 1_room; do
    python -B experiments/v3b_track.py "$TUM/rgbd_dataset_freiburg$seq" --out work/track/$seq/full
done
python -B experiments/v3b_track_report.py 1_desk 1_xyz 1_desk2 1_room --root "$TUM" --stage1 "$FIRST" --source work/track --output work/track/first_report
python -B -m unittest discover -s tests -p 'test_v3b_track*.py' -v
~~~

TUM 指向解压出的传感器目录，FIRST 指向原有 base 和 track 两个子目录的父目录。完整姿态矩阵只保存在工作区，公开结果仅为误差、时间及事件统计。使用新的输出目录，不将不同轮次的状态拼接。

## fr2/desk 长程漂移

这条属于已有训练空间，此处只做传感器跟踪实验，不作为新空间验证。保留 2821 个非查询输入，全部输出。参考只覆盖 2169 个时刻，另 652 个无动捕，和跟踪失效分开。[发出时轨迹](../results/v3b/track/fr2_desk/issued.csv)在共同参考上的 ATE 分别为 C0 45.27、C2 12.24、C7 31.93、full 11.28 cm。前阶段同一输入的[固定关键帧 C1](../results/v3/track/fr2_desk/trajectories.csv)为 9.91 cm，比本轮 full 低。C2 与 full 的相邻有效平移 RPE 分别 4.24、4.28 mm，旋转 RPE 分别 0.00494、0.00501 rad。

[362 份建图锚](../results/v3b/track/fr2_desk/anchors.csv)有 275 个可评分。175 次 BA 和 3 次图优化产生 219 条[历史修订](../results/v3b/track/fr2_desk/changes.csv)，涉及 190 个锚。119 条有动捕，其中位置更好 59 条、更差 60 条，转角更好 66 条、更差 53 条。锚点 ATE 从 11.3076 变为 11.3079 cm，延迟修订没有带来明确的终态位姿改善。窗口最多 16 个历史槽，估姿归档最多 160 张，单事件最多改动 15 个旧锚。运行时复算所有修订的旧版本和最终版本，均一致。P95 为 449 ms，未测独占或消费者时限。

沿用首组命令，把序列和汇总输入改为 2_desk。原始数据仍在工作区，逐次拒绝见[候选](../results/v3b/track/fr2_desk/loops.csv)与[事件](../results/v3b/track/fr2_desk/events.csv)。

## 传播与回环端点消融

[同一输入的四条独立轨迹](../results/v3b/track/contrast/issued.csv)与[关键帧终态](../results/v3b/track/contrast/anchors.csv)按首组相同的参考交集评分。write 不将写图相机作为下一帧里程计起点，但历史关键帧仍保留该次写图姿态，后面的直接配准和窗口可以看到这些修改。window 增加姿态传播和局部 BA。full 在 window 上加入经双票验证的有限历史回环。相邻臂之间的变化可能包括多次连续修正造成的历史差异。

观察到 room 的第一次回环通过后仍有大幅残差，加入探索性的 pin 对照。将通过原检验的两张旧图所给姿态取局部中点，固定活动窗口首端与当前端点，均匀分配初始校正，再用同一时间边和历史约束优化中间姿态。窗口内任何相邻边偏离原相对变换超过 60 mm 或 3° 时不接受。原有独立票之间和相对先验的上限不变。该分支额外计算同一时刻、同一输入因子的 full 软约束解，只用来解释[条件差异](../results/v3b/track/contrast/events.csv)。各步继续提交自己的结果，此后不保证与独立 full 的中间状态相同。

| 序列 | 发出 ATE cm write / window / full / pin | 修订后关键帧 ATE cm full / pin | 相邻有效平移 RPE mm full / pin |
|---|---:|---:|---:|
| desk | 7.27 / 5.64 / 4.39 / 4.48 | 3.05 / 2.93 | 10.49 / 10.86 |
| xyz | 6.83 / 4.58 / 4.29 / 4.18 | 3.89 / 3.77 | 6.10 / 6.31 |
| desk2 | 9.47 / 8.66 / 8.16 / 8.46 | 8.08 / 8.36 | 10.08 / 10.34 |
| room | 26.24 / 22.70 / 18.93 / 19.16 | 17.99 / 17.21 | 9.56 / 14.68 |

room 第 1056 对，两份旧图均通过双向几何验证。在同一组因子上，软约束解将相机移动 44.47 mm、1.93°，双票端点解移动 405.36 mm、22.43°。相对于第 112 对旧锚，实际提交姿态的参考相对误差分别为 34.90 cm / 20.77° 和 2.09 cm / 0.69°。本段 14 个回环时刻对应的 28 个旧锚完全对应，超出 10 cm 或 5° 的数量由 7 降到 0，平均相对误差从 8.23 cm / 4.57° 降到 2.13 cm / 1.25°。这里检查的是回环后实际提交相机与投票旧锚的相对姿态。[汇总](../results/v3b/track/votes/summary.csv)与[逐锚](../results/v3b/track/votes/common.csv)不能当成所有地点识别的召回率。

直接固定端点让 room 向旧图对齐得更好，同时令相邻运动跳变增大。在四段上 pin 相对 full 的相邻有效平移 RPE 均升高，发出时 ATE 仅 xyz 变好。保留 full 的原始结果，不据回环分数替换当前系统。

~~~bash
for seq in 1_desk 1_xyz 1_desk2 1_room; do
    for mode in write window pin; do
        python -B experiments/v3b_track.py "$TUM/rgbd_dataset_freiburg$seq" --out work/track/$seq/$mode --mode "$mode"
    done
done
python -B experiments/v3b_track_contrast.py 1_desk 1_xyz 1_desk2 1_room --root "$TUM" --stage1 "$FIRST" --source work/track --arms write window full pin --output work/track/contrast_report
python -B experiments/v3b_track_loops.py 1_desk 1_xyz 1_desk2 1_room --root "$TUM" --source work/track --arms full pin --output work/track/loop_report
~~~

## 不改变地图尺寸的快速前端

[FastFrontend](../src/splatgain/v3b_track_fast.py) 继续接收 640×480 传感器帧。相邻估姿使用半尺度图像金字塔、220 个角点的双向光流和点面修正，失败可回退全分辨率配准、广域匹配和 R0。关键帧直连在半尺度下最多取 320 个角点。每 16 对或出现直连冲突时做多视角核验，历史来源按 24 像素步长取样。每 32 对尝试局部 BA 和回环。旧图候选按二进制描述子分组直方图选前 12 张，重新比较 ORB 匹配并在前四名中做双向 SIFT 和深度验收。没有改变原图及写图格点尺寸。

保留首次 fast 和后续 fast_direct。后者只把直接关键帧配准恢复为全分辨率的原 register，必须显式传 FastFrontend(direct_full=True)。默认 FastFrontend() 和完整前端 full 均未启用该变化。两条开发序列在三种设置下分别接受 559/559 和 1319/1319。比较时未接旧地图，未等待实际传感器时钟，未调用 GPU。D54 nice 19 的单线程 CPU 开发重放与其他任务共享机器，每种设置一次，不能当成独占性能或板端时延。

| 输入 | 发出 ATE cm | 双票通过次数 | 前端普通帧 / 关键帧 P50 ms | 含解码普通帧 / 关键帧 P50 ms | 含解码普通帧 / 关键帧 P95 ms |
|---|---:|---:|---:|---:|---:|
| desk full | 4.39 | 6 | 44.23 / 373.56 | 未单录 | 未单录 |
| desk fast | 5.55 | 1 | 12.57 / 82.91 | 28.72 / 99.87 | 57.39 / 215.97 |
| desk fast_direct | 5.99 | 1 | 12.05 / 111.61 | 26.23 / 125.52 | 43.34 / 218.13 |
| room full | 18.93 | 14 | 40.44 / 345.46 | 未单录 | 未单录 |
| room fast | 27.21 | 0 | 12.22 / 63.83 | 26.63 / 80.40 | 43.04 / 154.68 |
| room fast_direct | 23.97 | 2 | 12.28 / 102.05 | 27.00 / 117.13 | 39.13 / 196.31 |

[时钟](../results/v3b/track/fast/clocks.csv)的 dt_ms 为 push 调用内部记录，sensor_ms 包含读入、解码和前端。两者均未含后续地图积分与消费者，首次 full 没有独立的逐包解码计时。分位数各自统计，不可相加。[轨迹](../results/v3b/track/fast/issued.csv)的分母保留全部非查询时刻。保留两次快速实验的[事件和谱信息](../results/v3b/track/fast/events.csv)。

room 的 fast 在第 1056 对找到了两份通过独立几何检验的旧图，提议相机与先验却分别相差 569 和 568 mm，均被原 450 mm 门槛拦截。随后也未获得双票通过。恢复全分辨率关键帧直连后，虽重新提交了两次回环，但[实际提交姿态相对旧锚](../results/v3b/track/fast/votes/summary.csv)的 4 个残差全部超出 10 cm 或 5°，均值 32.71 cm、18.42°。直接将通过票数当成几何纠正次数会高估收益。两种快速版本都未同时保持 full 的回环和估姿质量，不能据此主张实时建图改善。

~~~bash
for seq in 1_desk 1_room; do
    for mode in fast fast_direct; do
        python -B experiments/v3b_track.py "$TUM/rgbd_dataset_freiburg$seq" --out work/track/$seq/$mode --mode "$mode"
    done
done
python -B experiments/v3b_track_contrast.py 1_room 1_desk --root "$TUM" --stage1 "$FIRST" --source work/track --arms full fast fast_direct --output work/track/fast_report
python -B experiments/v3b_track_loops.py 1_room 1_desk --root "$TUM" --source work/track --arms full fast fast_direct --output work/track/fast_votes
~~~
