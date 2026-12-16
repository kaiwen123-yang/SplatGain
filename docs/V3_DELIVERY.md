# 实时交付、设备与资源

## 怎样读这些数字

[离线相机重放](../results/v3/delivery/summary.csv)使用传感器生成的独立 C0 轨迹，模拟器从每个预定写图的解码开始计时。[完整前端](../results/v3/live/queue/summary.csv)逐个读非查询 RGB-D、估姿、融合，并异步提出更新及渲染。[有丢弃的前端](../results/v3/live/drop/summary.csv)允许按时钟跳过迟到的非关键帧。前端的 RGB 时间为时钟起点，配对离线完成，没有实际相机传输与等待深度的成本。这三组是 D54 共享开发读数，不能计算同板加速比。

用 6 层几何网络，fr3 训练、种子 11、1024 token。base 是原融合。geo6 每次请求走完整六层。geo2 每五次走完整六层，另四次只运行前两层且共用最终输出头。浅层出口没有单独训练。学习的相机更新只用于图，不自动传递给跟踪。每次新写先取得前一份有效地图，将旧后台提案标为过时。每个后台队列只有一个在途任务。保留拒绝、过期、队列忙、失跟和丢弃。在读取查询图或参考前结束所有传感器更新并固定版本，按真实渲染完成时间回读。评估工具留存发布快照，主机内存包含这部分开销。

**三种时钟含义不同。** jobs 表中渲染完成时刻减该版本的源帧时刻是交付时延。队列的 P50/P95/P99 只对已完成渲染统计，准时率分母是全部预定时刻，包括未能发出渲染请求的时刻。handling 记录各输入的处置延迟，tracked 只统计已接受位姿，accepted_fps 只计成功跟踪。查询在其时刻可以取到的最近一次已完成版本可能已经很旧。用该图重渲染未见视角衡量质量，不能称为在预算内渲染了这张查询图。另将传感器至交付和传感器至查询均不超过 250 ms 的版本定义为新鲜，在[事后严格计罚](../results/v3/deadline/summary.csv)中，其余情况所有有效射线均记漏面、每条计 1 m。该敏感性分析不改变原时钟。

| 方案 | 场景 | 预定写图 | 准时张数，base / geo6 / geo2 | 有新鲜图查询数，base / geo6 / geo2 |
|---|---|---:|---:|---:|
| 已估相机 | desk | 72 | 34 / 37 / 37 | 4 / 3 / 4，共 14 |
| 已估相机 | xyz | 99 | 52 / 44 / 58 | 8 / 7 / 9，共 19 |
| 实时估姿全部入队 | desk | 72 | 0 / 1 / 1 | 0 / 0 / 0，共 14 |
| 实时估姿全部入队 | xyz | 99 | 0 / 1 / 1 | 0 / 0 / 0，共 19 |
| 允许掉帧且尽早发起渲染 | desk | 72 | 19 / 21 / 18 | 3 / 3 / 3，共 14 |
| 允许掉帧且尽早发起渲染 | xyz | 99 | 68 / 56 / 47 | 12 / 8 / 6，共 19 |

三组各 99 个查询中，来源超时为 47、99、18 次。共 297 个查询直接读到的版本都标为未精修，仍可能继承更早的更新。不得用后台提交数代替精修图交付数。全部入队时逐帧位姿和封存 C0 数值完全相同，积压却让所有学习提交都超过有效期或失效。允许掉帧时 desk 三臂均有 51 次预定写图没有位姿，最多延用约 13.57 s 的旧图。丢帧组同时把发起渲染的等待从 120 ms 调到 0 ms，不能据此单独归因调度效果。原时钟约每 8 对写图，查询总在最近一次预定写图的 7 对之后，本实验非逐帧地图刷新。

## 复跑

在仓库根目录，设置 PYTHONPATH=src:.，TUM 指向原生目录的父目录，MODEL 为训练完成的权重。每次使用独立输出目录，以 desk、每五个时刻调用一次深层为例。

~~~bash
python -B experiments/v3_delivery.py --tum "$TUM" --scene 1_desk --track work/base/desk_40/track.csv --model "$MODEL" --every 5 --output work/timed/desk_geo2
python -B experiments/v3_delivery.py --tum "$TUM" --scene 1_desk --live --check work/base/desk_40/track.csv --model "$MODEL" --every 5 --output work/live/desk_geo2
python -B experiments/v3_delivery.py --tum "$TUM" --scene 1_desk --live --drop-late 40 --publish 0 --model "$MODEL" --every 5 --output work/drop/desk_geo2
~~~

不提供 --model 得到 base。换 --every 1 得到 geo6。在两个场景的三臂齐备后按组运行 v3_delivery_report.py --root "$TUM" --source "$group" --output "$out"。基于三张已提交表运行 python -B experiments/v3_deadline.py --output work/new_deadline。

## 板端测量准备

已有 [D54](../results/v3/d54/latency_matrix.csv)、[笔记本 FP16](../results/v3/laptop/float16.csv) 与 [FP32](../results/v3/laptop/float32.csv) 推理下限。测的是批量 1、宽度 768、4 倍前馈层的稠密标准编码器，无训练梯度和稀疏几何网络。两种主机没有使用相同驱动与独占热稳态，不能外推 NX 上限。D54 容器 CPU 和内存以 cgroup 为准，board.json 的 MemTotal 为宿主机视角。

没有已确认的 Orin NX，未改功耗模式或频率。监测器仅读取已有状态。参考 [NVIDIA 模组供电说明](https://docs.nvidia.com/jetson/archives/r36.5/DeveloperGuide/SD/PlatformPowerAndPerformance/JetsonOrinNanoSeriesJetsonOrinNxSeriesAndJetsonAgxOrinSeries.html)按 VDD_IN 标签找唯一电压和电流通道，拒绝以其它通道或零代替。按实际采样间隔梯形积分，超过三个周期的间隙不积分，完整能量留空。模块输入功率不含未供电于该模块的外设。该监测器的主机检查只验证时间线和缺测逻辑。正式能耗还需要确认物理供电边界、系统独占、散热、频率及实际稳态；TensorRT 兼容性没有实测。

~~~bash
python -B experiments/s2_board.py --output work/nx/board.json
python -B experiments/v3_board_run.py --output work/nx/probe -- python -B experiments/v3_edge.py --run-cuda --tokens 1024 2048 4096 8192 --dtype float16 --warmup 10 --repeats 50 --output work/nx/encoder.csv
~~~

监测器在未识别 NX 时返回 2 并不启动目标。--host-test 仅作主机功能检查。启动至进程退出全程记录，无按时间中止机制。

## 第二轮设备复测

[工作站矩阵 FP16](../results/v3/d54/extended_float16.csv)及[FP32](../results/v3/d54/extended_float32.csv)各补到 12 个形状，预热 10、记录 50。显卡有其它任务时推迟了第二批启动；扩展矩阵部分时段与其它负载相交。24 层 4096 token FP16 在第一轮 12.40 ms、扩展矩阵 29.30 ms，均保留，不能从中挑一遍作正式速度。

在 D54 空闲窗口另开 [渲染器复测](../results/v3/guarded/renderer.csv)。基于已封存 desk 给定位姿、单一建图视角。进程在每轮前后检查当前 GPU 计算进程。共 240 条计时和 63 条截止记录，检查点均未见其它 GPU 进程。该检查不能证明整机独占或排除采样间的短作业。

| 实现与模式 | 16000 点中位 ms | 64000 点中位 ms | 198577 点中位 ms |
|---|---:|---:|---:|
| 原 Tiled 前向，含主机读写 | 43.86 | 84.05 | 198.39 |
| 原 Tiled 前向与反向 | 68.98 | 138.07 | 347.68 |
| gsplat 设备驻留前向 | 2.11 | 1.36 | 1.11 |
| gsplat 设备驻留前向与反向 | 3.34 | 2.60 | 3.06 |

两组精度、传输、遮挡、累积深度和梯度计算不同，点数也不等同实际参与合成的贡献数。不能用两行相除作为同算法加速倍数。

[交替顺序和三轮截止](../results/v3/guarded/deadline.csv)从起始图和已驻留的关键帧开始，完整跑到 64 步，在 1、2、4、8、16、32、64 步物化 CPU 版本。对 500/1000/2000 ms 分别选用截止前已完成的版本。每轮 D5 均为原图、16、64 步。按[原投影](../results/v3/guarded/timed_summary.csv)相应约为 8.16、4.74、13.52 cm，64 步反弹受偏轴问题影响。没有把 64 步缩成 16 步或按时间杀进程。该实验未计实时估姿、建图前缀、初始化关键帧传输和最终消费。不能当整机帧率。

~~~bash
python -B experiments/v3_map_profile.py "$TUM/rgbd_dataset_freiburg1_desk" --map work/opt/desk_supplied/D0_k0.npz --folder work/guarded --warmup 5 --trials 20 --repeats 3 --budgets 500 1000 2000 --exclusive
~~~
