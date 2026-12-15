# 本机六层训练入口与用卡判断

[日程](IROS_SYSTEM.md) · [CUDA 试跑](../experiments/s2_preflight.py) · [记录](../results/s2/preflight.json) · [板端信息读取](../experiments/s2_board.py)

**这批 48 区域的开发工作不需要另租卡。** 本机 RTX 5080 Laptop 已能执行六层前向、反向、参数更新和断点续跑。显存统计只覆盖缓存特征的训练进程中 PyTorch 分配的张量。没有大场景长记忆的联合反传、显存常驻地图、多视角梯度缓冲、12/24 层或 1024–8192 个信息单元的压力实测，不能按此数推断正式训练的显存和卡时。

| 试验 | 层 / 宽 / 头 | 参数 | 批量 | 预热 / 统计步 | 框架已分配峰值 | 框架保留峰值 | 含小批传输的均值 |
|---|---|---:|---:|---|---:|---:|---:|
| 小模型训练入口 | 6 / 32 / 4 | 82,092 | 8 | 20 / 100 | 71.92 MiB | 74 MiB | 20.51 ms/步 |
| 同宽原型容量检查 | 6 / 768 / 12 | 42,667,788 | 1 | 1 / 3 | 877.87 MiB | 984 MiB | 28.90 ms/步 |

每份样本固定 48 个区域，三帧证据已预先算好。FP32、AdamW、梯度范数裁剪、CUDA 同步。使用 Bonn、桌面、走廊的建图样本，未使用办公室。小模型首步含初始化约 1.62 秒，之后 100 步中缓存取样与传输平均约 0.58 ms，训练平均约 19.93 ms，每秒约 48.76 次有效更新。第二行只证明能跑通，4 步后释放，未保留训练权重。后台负载可能变化，没有独占计时。

小模型在第 120 次更新后把模型、优化器、采样器与 CPU/GPU 随机状态序列化到内存，另建实例重载。第 121 步损失与权重逐值一致。用该实例在未参与此试跑拟合的厨房六张已有地图上执行真实参数编辑，6/6 都改变了渲染深度。这里用当前建图相机检验写回通路，不能代替新视角的质量评价。分块核显式申请量另记，不计入上表分配峰值，也没有把快照与推理的峰值算作训练。

WSL 环境需有可用的 PyTorch CUDA、NumPy 与编译器。只使用既有本地依赖，未修改系统安装。先生成 [S2 样本](S2_MODEL.md)，再执行以下命令。

~~~bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B experiments/s2_preflight.py --folder work/s2/features01 --output work/s2/preflight_repeat.json
python3 -B -m unittest discover -s tests -p test_s2_preflight.py -v
python3 -B experiments/s2_board.py --output work/s2/board_local.json
~~~

当前只有工作站环境。最后一条命令只读取本机设备树、可用内存与工具情况。仅识别为 Orin NX 时尝试读取功耗模式与温度，不更改设置。本机未识别为 NX，未测板载功耗或热稳态。模型没有通过独立确认时，不用单步吞吐为扩大训练提供依据。
