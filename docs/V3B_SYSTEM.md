# 第二阶段闭环与复现实验

2026-12-16 · [结果解读](V3B_REPORT.md) · [唯一规划](IROS_SYSTEM.md) · [在线入口](../experiments/v3b_stream.py) · [回放核验](../experiments/v3b_audit.py) · [分母检查](../experiments/v3b_report.py)

## 哪些数据进入系统

输入为 TUM 注册的 640×480 RGB-D 传感器对，保留初始顺序和编号。从第 39 对起每 40 对留出一次。其余每对均递交跟踪器，隔帧控制单列。第 0、8、16… 对是预定建图时刻，跟踪无输出时保留失败记录，不另选帧填补。沿用第一个阶段的 low，建图时取两个方向索引 1、5、9…，相机主点同步变换，地图输入为 160×120。渲染与评估回到 640×480。输入端无查询图、参考姿态、真值语义掩膜和预先算好的轨迹。

1. 每个写图时刻冻结上一版，交给[前端](V3B_TRACK.md)使用。关键帧选择、恢复、局部 BA 和双票回环给出当时的写图相机和有限个旧锚的新相机。过去已发出的轨迹不追改。前端通过接入的地图取射线，即使读过地图也可能拒绝相机调整。
2. [Atlas](../src/splatgain/v3b_atlas.py) 区分数组行号与永久 ID。记录出生锚、分裂父 ID、最后看到时刻和最多 16 次写图的像素支持。新增 ID 单调增加，退役后不复用。先改锚，再以新观测复核上一批提案，最后融合，后两步共用一次写图的分裂上限 16。首帧按有效观测初始化，以后每次新增最多 3072 点。
3. 地图更新采用固定多来源关联 fixed。历史观测所在锚修订时，将该观测在新旧相机下的世界坐标差除以累计支持次数，加入中心。所属锚的旋转左乘局部轴，所以协方差一起旋转。对普通融合的均值，这等价于固定对应重算。学习产生的中心偏移保留在世界坐标轴上。分裂子点继承父点支持。不会对已生成的网络偏移重做优化。
4. [学习算子](V3B_LEARN.md) 读取当前试融合地图和上一观测，选 204 个位置，使用 1024 个 token。每个位置可保留、改参、删除或拒绝出生、分裂，也可暂缓。共享相机修正只作用在写入坐标上。下一次相机估计可能经地图发生变化。审核版在即时提交前另查最多六张历史观测，排除网络已用的两张。双重审核还在暂缓提案通过下一观测后查这组历史，至少两份支持。撤销分裂时同时复原母点和退役子点。过期、ID 或参数不符、不可见均单列。
5. [发布器](../src/splatgain/v3b_publish.py) 的版本由写图编号、改锚代号、精修号组成。一个后台精修槽，一个渲染线程，另可保留一张最新待渲染图。普通融合先发布。精修提交须仍在原版本、未被下一写图冻结、未超过期限。改锚同时清空旧可见图，拒绝旧代号的在途渲染。CPU 实际取回 RGB、累积深度矩和不透明度后才算 ready。无时限同步质量试验不启动消费者。
6. 完成后才打开查询和动捕。只用首个有动捕的实际传感器相机确定坐标变换。按稀疏编辑记录、改锚和输入顺序重新构图，逐写核对点数与改锚代号，末图核对模型指纹、ID、所属锚、父 ID 和最后可见时刻。评分使用原始和限幅投影的累计不透明度首次达到 0.5 的硬深度。消费者的深度矩不作硬深度真值。

**缓存范围**　前端历史特征最多 160 张，活动支持最多 16 次，解码在途最多 3 个。完整地图仍可增长。离线回放用的轨迹、事件和已接受补丁在进程结束时落盘，内存随记录增加。尚未做到恒定整机内存或中途恢复整条在线流。训练可从检查点恢复，实验按已封存的独立试验恢复，途中异常需另存目录重跑该试验。

## 读数的三种时刻

| 名称 | 含义 |
|---|---|
| prefix | 无实时约束下按输入顺序取查询之前最近一次建图的逻辑版本。异步模式不表示查询到达时已经交付 |
| available | 按相机采集时刻回查真实主机已收到且仍有效的最新版本，缺图保留。再从该地图离线渲染查询视角 |
| final | 全程结束后的末图，用于观察持久影响，包含对该查询而言更晚的输入 |

有节拍时以每对 RGB 和深度时间戳的较晚者为到达时刻，减去首对对应值。timely 是一个写图时刻至少有一张图在 250 ms 内到主机。timely_updated 只数这次有非空即时编辑且对应精修图按时到达的时刻。延后确认的改动可进入后续基础图，其计数另看 writes 中的 delayed_accepted。feedback_after_edit 要求下一次跟踪真的读到相应版本并用了地图射线，不保证最后采用地图约束。fresh_views 指查询时刻仍有图、且从来源包到查询的图龄不超过 250 ms。available_ok2 和 fresh_ok2 按全部有参考深度的查询像素计算，过时或无图不会提高分数。带 penalty 的列对缺失按 1 m 记账，只作额外诊断。

## 同一传感器轨迹的改锚实验

取[独立前端](V3B_TRACK.md)的全量修订流，不加学习反馈。write 只影响新写入，rigid 按出生锚刚体搬移，fixed 按多来源重估，replay 从冻结前缀重融合最近窗口。重融合会退役重新生成的旧 ID，此项只用于原融合对照。下表是限幅末图命中 L1，单位 cm。

| 场景 | write | rigid | fixed | replay |
|---|---:|---:|---:|---:|
| desk | 10.61 | 10.24 | 10.17 | 10.39 |
| desk2 | 13.53 | 13.57 | 13.57 | 13.58 |
| xyz | 7.03 | 6.82 | 6.78 | 6.84 |
| room | 36.53 | 36.30 | 36.39 | 36.41 |
| fr2/desk | 34.69 | 34.73 | 34.74 | 34.76 |

[fr1 原表](../results/v3b/anchors/fr1/summary.csv) · [fr2/desk 原表](../results/v3b/anchors/fr2_desk/summary.csv)。room 的 fixed 漏面 7.43% → 8.00%，计入缺失后的误差 41.25 → 41.48 cm。fr2/desk 有 18 个查询缺参考，每种策略均保留。

## 复现入口

在 Linux 的项目环境使用 PyTorch 和 CUDA，实时渲染需 gsplat 1.5.3。TUM 指向各 rgbd_dataset_freiburg* 目录的上层，GEO 指向[续训步骤](V3B_LEARN.md)产生的 geo_11/model.pt。场景目录与汇总目录使用新位置。每次在线实验用独立进程。下面用 Bash 展示可复查的调用，批量作业可按场景分开。

~~~bash
set -eu
export PYTHONPATH="src:.:${PYTHONPATH:-}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
S=(1_desk 1_desk2 1_xyz 1_room)
trial() {
  local s="$1" arm="$2"
  shift 2
  python -B experiments/v3b_stream.py "$s" --tum "$TUM" --out "work/system/$s/$arm" --feedback "$@"
  python -B experiments/v3b_audit.py --tum "$TUM" "$s/$arm"
}
net=(--model "$GEO" --delay)
for s in "${S[@]}"; do
  python -B experiments/v3b_anchors.py "$s" --tum "$TUM" --track work/track
  trial "$s" seed --sync
  trial "$s" geo --sync "${net[@]}"
  trial "$s" guard --sync "${net[@]}" --guard
  trial "$s" match --sync "${net[@]}" --guard --graph --compact
  trial "$s" both --sync "${net[@]}" --guard --graph --compact --guard-delay
  python -B experiments/v3b_transplant.py "$s" --tum "$TUM" --arms seed geo guard both
done
python -B experiments/v3b_report.py --scenes "${S[@]}" --arms seed geo guard \
  --transplant-root work/transplant --out work/readout/coupled
python -B experiments/v3b_report.py --scenes "${S[@]}" --arms match both \
  --transplant-root work/transplant --transplant-arms both --out work/readout/witness
python -B experiments/v3b_pixel_pairs.py --tum "$TUM" --images work/xyzfilm --out work/readout/pixels.csv
python -B experiments/v3b_summary.py --source work/readout --out work/readout
python -B experiments/v3b_xyz_film.py --source work/xyzfilm --table work/readout/pixels.csv \
  --output work/video --font "$FONT" --bold "$BOLD"
~~~

第二段影片的输入来自[地图干预](V3B_MAP.md)中的 desk2_R5，依次执行 v3b_views.py --source "$CASE" --root "$DESK2" --output work/views 和 v3b_film.py --source work/views --output work/video --font "$FONT" --bold "$BOLD"。视频需要本地中文字体、Pillow 和 FFmpeg，逐帧读数为已登记的固定试验，变更试验时需同步重算片尾汇总。

~~~bash
fast=(--paced --front fast --render --renderer covariance --skip-stale)
for s in 1_desk 1_room; do
  trial "$s" async --render "${net[@]}"
  trial "$s" live --render --paced "${net[@]}"
  trial "$s" base_live --render --paced
  trial "$s" pipe_seed "${fast[@]}" --pipeline
  trial "$s" pipe_geo "${fast[@]}" --pipeline "${net[@]}"
done
for extra in standard compact; do
  opts=()
  if [ "$extra" = compact ]; then opts=(--compact); fi
  python -B experiments/v3b_graph_check.py 1_desk --tum "$TUM" --model "$GEO" \
    "${opts[@]}" --out "work/readout/check_$extra.csv"
done
python -B experiments/v3b_report.py --scenes 1_desk 1_room --arms pipe_seed pipe_geo --out work/readout/pipeline
~~~

[clock](../results/v3b/system/clock/runs.csv) 还记录 fast_seed、fast_geo 和加 --stride 2 的 stride_seed、stride_geo。 [repeated](../results/v3b/system/repeated/runs.csv) 的 seq 和 buf 分别为 fast 和 fast 加 --pipeline，seed 与 geo 区分是否调用网络。 [active](../results/v3b/system/active/runs.csv) 用 pipe_geo 比较全图 all 和 --active 2 的 recent，后者会改变候选与遮挡支持。[graph](../results/v3b/system/graph/runs.csv) 用 pipe_geo 比较 eager 与 --graph。[compact](../results/v3b/system/compact/runs.csv) 和[重复](../results/v3b/system/compact_repeat/runs.csv) 在 --graph 上比较 std 与 --compact，后缀是轮次。消费者 covariance 从旋转和尺度直接在 GPU 组装协方差，[20 张同图对照](../results/v3b/system/parity.csv)另列。不同前端、预热、并发负载和模型不能混作单因素比较。

[主表生成器](../experiments/v3b_summary.py) 可只用仓库数字重新计算。执行 python -B experiments/v3b_summary.py --out work/scores。汇总器要求新文件，避免覆盖已有结果。

## 三模型、三种子、四序列的反馈实验

f_geo、f_plain、f_mlp 分别是几何 Transformer、普通全注意力 Transformer、池化 MLP，数字后缀是训练种子 11、29、47。使用几何网络的同一前端与发布入口，均无额外历史硬审核，保留下一帧复核与撤回。三种架构统一启用 --graph 和 --compact。D54 将每个模型分两条进程，分别按 room 后 desk、xyz 后 desk2 执行，低优先级独立目录。传感器、查询、建图间隔和地图起点相同；进入后续帧后网络会改变状态、候选和轨迹。完全冻结输入的单次操作比较另见[学习专题](V3B_LEARN.md)。

沿用上方的 Bash 函数和数组。FIT 指向第二阶段训练输出的 fit 文件夹。可逐个重跑缺失的独立实验。主表用 12 个序列与种子的配对比较方法，标准差对三个种子各自的四段均值计算，不能当作 12 个独立场景的置信区间。带 pose_ 的读数来自移植轨迹重新融合，edit_ 是该方法原末图减去这张移植图。此处的 edit_l1_cm 各用自己的命中集合，需与漏面和缺失罚值一起解读。[第 11 号种子共同命中](../results/v3b/system/common.csv)另查。

~~~bash
arms=()
for method in geo plain mlp; do
  for seed in 11 29 47; do
    id="${method}_$seed"
    arm="f_$id"
    arms+=("$arm")
    for s in "${S[@]}"; do
      trial "$s" "$arm" --model "$FIT/$id/model.pt" --sync --delay --graph --compact
      python -B experiments/v3b_transplant.py "$s" --tum "$TUM" --arms "$arm"
    done
  done
done
python -B experiments/v3b_report.py --scenes "${S[@]}" --arms "${arms[@]}" \
  --transplant-root work/transplant --out work/readout/factorial
python -B experiments/v3b_factorial.py --source work/readout/factorial \
  --control work/readout/coupled --out work/readout/factorial
~~~

## 第二阶段成果短片与单表

[表格生成](../experiments/v3b_show.py)只依赖数值结果和字体。[素材提取](../experiments/v3b_show_sources.py)只读已封存的地图和轨迹。desk2 提取第 90 至 365 对中的传感器输入，room 取 240 个采样画面，另对第 199 至 439 对在同一真实视角读取两个版本的 desk2 末图。片中播放速度由解说时间确定。连续视角只展示效果，打分沿用原留出集。片头旋转图以 230363 个真实高斯中心和颜色作三维点投影。只在本地使用数据、配音及影片。

~~~bash
for part in desk2 room maps; do
  python -B experiments/v3b_show_sources.py "$part" --tum "$TUM" --work work \
    --old "$FIRST_TRACK" --out work/v3b/show/assets
done
~~~

FIRST_TRACK 为第一阶段含 1_room/C7 和 1_desk2/C7 的轨迹目录。在制作机保留相同相对位置的 assets，将 v3b_views.py 的 desk2 图像包放到 work/v3b/vis，v3b_pixel_pairs.py 的 xyz 图像包放到 work/v3b/xyz。PowerShell 使用本地中文语音和微软雅黑、Arial 字体目录，Python 需能导入 src、仓库根目录、Pillow、OpenCV 与 FFmpeg 或 imageio_ffmpeg。

~~~powershell
python -B experiments/v3b_show.py --fonts "$Fonts" --out work/v3b/show
./experiments/v3b_show_voice.ps1 -Output work/v3b/show/voice -Rate 3
python -B experiments/v3b_show_encode.py --fonts "$Fonts" --finish
~~~

生成器支持 --segments 逐段重建和 --force 刷新旧段。第 0 至 10 段合成一个视频，片尾和单独的八行表共用同一张图。若替换实验，应同时修订讲解与镜头里的数字，核实逐帧计数后再发布。
