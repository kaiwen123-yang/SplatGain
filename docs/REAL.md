# B1 · 实采高斯地图更新实验平台

[冻结协议](REAL_PROTOCOL.md) · [Bonn 输入](BONN_INPUT.md) · [VisTa3D 输入](VISTA_INPUT.md) · [指标定义](EVENT_METRICS.md) · [逐事件结果](../results/real_v1/events.csv) · [一致性记录](../results/real_v1/checks.json)

## 这套平台实际测了什么

两个实采 RGB-D 片段，给定相机轨迹，从空图开始执行 60 次真实地图事务，含 2 次冷启动。每次都保留地图、优化器动量、候选、时间戳、观测与动作哈希。每个事件用同一组留出射线比较两支的输出。全程没有用留出深度拟合高斯或排序候选。

当前底座为仓库内的可重放高斯写入器，采用世界坐标系各向同性高斯、透视投影椭圆、RGB 和不透明度优化。它不调用 GOFusion 的 C++ 后端，没有在线估计位姿，也未接入 B0 的生成网络。这里验证的是一次操作的影响能否被重复测量。尚不支持宣称完整 SLAM 性能、导航收益、网络创新成立或等时优于现有方法。

| 实采开发片段 | 建图 / 留出 | 参考来源 | 最终点数 | 最后地图全图正确覆盖率 @10 cm |
|---|---:|---|---:|---:|
| Bonn static_close_far | 24 / 8 | OptiTrack 位姿与独立 Leica BLK360 静态扫描投影 | 5,085 | 72.582% |
| VisTa3D cartridge | 36 / 12 | 作者估计的相机姿态、结构光扫描配准物体与融合背景 | 8,238 | 43.813% |

输入原图 640×480，实验按相同整数像素步长 4 取样到 160×120，并同步修正主点和焦距。给定相机轨迹可能含整段后验信息。VisTa3D 的物体与背景参考强度不同，后者受配准和融合限制。其最终全图覆盖较低，物体区 52.394%，边界区 18.910%，应作为暴露真实失败的开发片段。Bonn 对齐诊断 P95 也很大。两段不横向排名，留出插帧不能代表跨场景盲测。

### 同一旧图、同样优化，只改变有无可选增密

下表排除每段首帧没有可选点的冷启动。正负按净正确射线计数，分母为事件与各留出视角的有效参考数之和。重复使用的查询视角和相邻像素高度相关。这些是描述性结果，不能解读为新的独立样本或最终地图的累计提升。

| 片段与阈值 | 有候选事件 | 正 / 负事件 | 补回 | 破坏 | 净变化 | 每事件加权净变化 pp |
|---|---:|---:|---:|---:|---:|---:|
| Bonn 10 cm | 23 | 18 / 5 | 1,902 | 766 | +1,136 | +0.03374 |
| Bonn 5 cm | 23 | 19 / 4 | 2,210 | 1,084 | +1,126 | +0.03344 |
| VisTa3D 10 cm | 35 | 32 / 3 | 10,976 | 3,404 | +7,572 | +0.09511 |
| VisTa3D 5 cm | 35 | 32 / 3 | 7,890 | 2,511 | +5,379 | +0.06756 |

**值得先看的事件**。Bonn #1 的 PSNR 提高 0.0259 dB，几何净损失 27 条，经过后面两个固定事务后反转为净补回 13 条。Bonn #4 的 PSNR 降 0.0697 dB，几何补回 286 条、破坏 37 条，净增 249 条。VisTa3D #35 净损失 70 条，位于末尾，未来窗口截尾。10 cm 下有 27/58 个事件的 PSNR 与净变化符号相反，只按符号计数，含极小数值，未设实际显著阈值。

**单点验证**。对于每个已执行可选点，从同一状态保留其余点，单独去掉它并重新执行相同优化。Bonn 的 1,104 个点中，199 正向、748 净零、157 负向。VisTa3D 的 1,680 个点中，912 正向、636 净零、132 负向。58 批中有 53 批的单点净计数之和和整批净计数不同。净零可能包含相互抵消的补回和破坏。未执行的候选没有这份标签。

## 快速复核

### 不下载数据，离线读回公开结果

Windows 和 Linux 都可以。运行位置为仓库根目录。可先安装 python -m pip install -e . 或使用下面的 PYTHONPATH。用浏览器打开 work/events.html，可选场景、分支、区域、阈值和具体事件。无原图的公开结果不会生成像素页。

~~~bash
export PYTHONPATH=src
python3 -m splatgain.real.verify results/real_v1/bonn_report.json.gz
python3 -m splatgain.real.verify results/real_v1/vista_report.json.gz
python3 -m splatgain.real.dashboard results/real_v1/bonn_report.json.gz \
  results/real_v1/vista_report.json.gz --output work/events.html
~~~

### 本机 WSL 复跑

已验证 Ubuntu 22.04、Python 3.10、NumPy 1.26.4、Pillow 12.2、OpenCV 4.10、g++、CUDA 12.8。使用系统 python3 即可。其他机器可以使用隔离虚拟环境安装 python -m pip install -e '.[real]'。首次按需编译 C++17 共享库。CPU 使用 g++，CUDA 查询另需 nvcc 和可用 NVIDIA GPU，指定 --device cpu 可不依赖 CUDA。CPU 固定顺序生成候选、分桶和优化，GPU 用于前向查询。设备参数只改变评测渲染路径。编译产物在 work/build 中。

~~~bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
SPLATGAIN_CUDA_TEST=1 python3 -m unittest discover -s tests -v
~~~

若本机已存在 work/real/bonn/sequence.json 和 work/real/vista/sequence.json，直接跳到运行。新克隆只需选择所需场景，明确使用 --download 或 --fetch 才访问官方数据源。先核对各自数据条款。不要把原始数据提交到 GitHub。

~~~bash
python3 -m splatgain.real.vista --download --audit
python3 -m splatgain.real.bonn work/real/bonn/raw/rgbd_bonn_static_close_far \
  work/real/bonn/raw/rgbd_bonn_groundtruth_1mm_section.zip work/real/bonn --fetch --audit
~~~

**一次采集、打分、校验、单点干预、二次采集核对和汇总**。命令拒绝覆盖已有运行目录。可只传一段清单，省略 --probes 只做逐批评估，省略 --repeat 不进行独立二次采集。

~~~bash
python3 experiments/run_real.py work/real/bonn/sequence.json work/real/vista/sequence.json \
  --out work/benchmark_01 --device cuda --repeat --probes
~~~

各输入按传入顺序放进 sequence_00、sequence_01。每份输出包含 archive/ 事件前快照、最终地图与清单，report.json 全部指标，views/ 逐事件压缩的逐视角明细，verified.json 审计结果，以及按需生成的 probes/ 和 repeat/。顶层 events.html 不依赖互联网。--repeat 检查采集，可用下方 score 再检验一遍完整打分。

### 本机已保留的首轮实验

两个场景在 work/real/{bonn,vista} 下各保留 tx01、tx02、report01.json、report02.json、views01、views02、probes 和 labels_v1。tx02 由独立第二次建图得到。report02 含每个优化步；report01 是同一协议早期版本，未分开两次连续优化。不要将 report01 当含逐步指标的完整 v1 报告。

~~~bash
d=work/real/bonn
python3 -m splatgain.real.verify "$d/report02.json" --details "$d/views02"
python3 -m splatgain.real score "$d/sequence.json" "$d/tx02" --device cuda \
  --event 4 --output work/replay_event4.json
python3 -m splatgain.real score "$d/sequence.json" "$d/tx02" --device cuda \
  --event 4 --omit 0 --output work/replay_drop0.json
python3 -m splatgain.real.inspect_event "$d/sequence.json" "$d/tx02" --event 4 \
  --branch paired --cm 10 --device cuda --output work/bonn_4.html
~~~

--event 为从零开始的建图索引。默认移除当次整组可选点。--omit 0 只移除第 0 个可选点，--omit 0 2 可移除指定子集，仅写 --omit 且不跟编号可做安慰剂。细看优化第一步可用 --branch step_1。--query-id 0017 仅看指定留出视角。输出路径请使用新文件名。带 --event 的部分报告只用于单次诊断，完整性审计要求所有帧都存在。

单独重建所有点的删除效果、导出候选特征和训练目标、生成可点击的实拍像素页，可使用下列接口。默认输出的像素页只对应 paired、10 cm、全图，不随面板筛选改变。其他诊断用 inspect_event 指定分支。

~~~bash
python3 -m splatgain.real.probe "$d/sequence.json" "$d/tx02" \
  --event 4 --device cuda --output work/points_event4.json
python3 experiments/export_labels.py "$d/sequence.json" "$d/tx02" \
  results/real_v1/bonn_probes.json.gz work/labels_bonn_new
python3 experiments/export_pixels.py \
  --set "$d/sequence.json" "$d/tx02" results/real_v1/bonn_report.json.gz \
  --set work/real/vista/sequence.json work/real/vista/tx02 results/real_v1/vista_report.json.gz \
  --out work/private_review
~~~

打开 work/private_review/index.html。浏览器直接读本地文件，无需服务器。保留同目录下 pixels/ 的相对结构。页面含真实图像，限本地按数据条款使用。脚本会从归档重新渲染，对比页面全图计数和冻结记录，检测错配。只需单事件时不要生成全部页面。

## 如何解释各分支

| 键 | 对照 → 比较 | 可回答的问题 |
|---|---|---|
| update | 输入前 → 真实提交后 | 整个事务改动了多少 |
| base | 输入前 → 仅按未覆盖处拓图 | 新见表面的影响 |
| insert | 仅基础图 → 基础图加可选点 | 即时写入对阈值深度的影响 |
| step_1、step_2 | 该优化步前 → 该优化步后 | 颜色与不透明度迭代的作用 |
| refine | 已写入 → 全部优化后 | 连续步骤合计 |
| paired | 跳过可选点并优化 → 写入可选点并同等优化 | 本组可选增密对已优化地图的净影响 |
| future | 从 paired 的两支再执行相同两次后续事务 | 固定后续计划下是否仍然有益。每段最后两个事件不补零 |

指定 --omit 时 insert 与 paired 的对照只删指定点。future 使用原记录中后续加入的高斯及相同训练图像，绝不重新为对照支调度候选。用原计划消除了动作变化的混杂，也限制了解释范围。它不是持续重规划策略的总效应。

## 计算、复现与边界

- 反投影地图到相机，先判断当前阈值命中，再对无命中处按步长 2 采样。已命中处按 8×8 像素图块取 RGB 平方误差峰，稳定排序，最多追加 48 个。半径由光轴 Z、焦距与像素尺度确定。颜色取自当前建图帧，基础点和可选点的初始透明度分别为 0.78 与 0.55。两次带动量的光度优化，步长 0.012、动量 0.8，固定中心尺度。无随机采样，参数、动量及候选快照足以恢复这个实现。
- 绝对不透明度阈值 0.5，背景黑，4σ 截断。CPU 固定遍历顺序求 RGB 和透明度偏导；几何变化可来自新增点、遮挡或不透明度跨阈。与深度期望、真实实体首交点及网格不是同一种读出。
- 本次独立两轮采集按帧输入、旧状态、候选和提交后状态逐项匹配，两个评分版本共有分支完全相同。空分支逐事件重做并比较状态。两段另各抽 #4 核查无干预、CPU/CUDA 和单候选，所查矩阵相同，PSNR 最大差低于 2×10⁻⁸ dB。4,760 个矩阵通过支持集合与逐视角重聚合检查。小数重放依赖硬件、编译器和数值库，发生漂移时应单独重采而非绕过校验。
- 参考计时只反映本机工作负载。第二轮建图核心累计 Bonn 约 0.93 s、VisTa3D 约 1.42 s，不含读取和归档。第二轮离线打分约 28 s 和 61 s，两段有并行，另有单点删除与图表生成成本。没有测完整原系统的端到端吞吐，不能声称实时或算力无增加。
- 评分器 [evaluate_view](EVENT_METRICS.md) 可独立接收外部系统两支 RGB 和 Z。接入完整 GOFusion 应按[候选与写入位置](GOFUSION.md)捕获旧参数、优化器、可见性和随机数，并分别从两支导出同相机数据。不要把本参考写入器的候选分数或速度等同于原系统。
- 训练建议按物理场景划分，features.csv 与 targets.csv 只能通过四个键配对，严禁把参考计数和未来特征送入在线策略。当前只对实际选择的点做过删除干预，存在选择偏差。若研究重新排序，需对未入选候选做受控插入或随机化试验。
