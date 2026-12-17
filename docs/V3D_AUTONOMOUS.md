# 七段 TUM 自主跟踪与建图

[两轮结论与视频导读](V3D_FINDINGS.md) · [现行规划](IROS_SYSTEM.md) · [上一次的同轨建图对照](V3C_SERIES.md) · [输入适配检查](../results/v3d/input/check.csv)

## 独立运行结果

[七段共 14 条系统记录](../results/v3d/detail.csv) · [七段等权均值和逐项胜负](../results/v3d/macro.csv) · [四段自研轨迹重放检验](../results/v3d/replay/check.csv)

同一张显卡分别完成 14 次独占运行。每侧给出 12028 个传感器时刻，完成 1543 次建图。自研输出 12028 个相机，GOFusion 适配版输出 11990 个。后者缺的 38 个都在各段最后一次深度包之后，已计入覆盖率。轨迹比较有 11327 个共同有效时刻，地图评分为 287 张未用来更新的真实观测。

| 七段等权 | SplatGain | GOFusion 适配版 | 自研占优段数 |
|---|---:|---:|---:|
| 首发 ATE ↓ cm | 8.24 | 8.06 | 2/7 |
| 首发相邻平移 RPE ↓ mm | 6.70 | 7.92 | 7/7 |
| 末态 ATE ↓ cm | 8.21 | 7.14 | 2/7 |
| 末态相邻平移 RPE ↓ mm | 12.34 | 7.48 | 2/7 |
| 命中深度误差 ↓ cm | 16.58 | 13.32 | 3/7 |
| 共同命中误差 ↓ cm | 16.51 | 12.90 | 1/7 |
| 漏面罚 1 m 后 ↓ cm | 18.31 | 13.87 | 1/7 |
| 2 cm 正确率 ↑ | 22.16% | 34.97% | 1/7 |
| 漏面 ↓ | 2.32% | 0.77% | 0/7 |
| PSNR ↑ dB | 12.46 | 14.45 | 0/7 |
| SSIM ↑ | 0.448 | 0.533 | 0/7 |
| LPIPS Squeeze ↓ | 0.414 | 0.323 | 0/7 |
| 总耗时 ↓ s | 175.47 | 179.99 | 5/7 |
| 扣输入适配后 ↓ s | 175.47 | 119.98 | 0/7 |
| 有效位姿吞吐 ↑ 帧/秒 | 9.95 | 9.62 | 5/7 |
| 峰值显存增量 ↓ MiB | 2361 | 2512 | 4/7 |
| 进程峰值 RSS ↓ MiB | 3088 | 3707 | 6/7 |

**变化最大的几段。** [fr1/xyz](../results/v3d/1_xyz/systems.csv) 的 2 cm 正确率从自研的 11.81% 到外部的 57.28%，[fr3 长办公室](../results/v3d/3_long_office_household/systems.csv)的命中 L1 为 20.40 和 9.47 cm。[fr2/xyz](../results/v3d/2_xyz/systems.csv) 是自研同时取得更低首发 ATE 和更高 2 cm 正确率的一段。[room](../results/v3d/1_room/systems.csv) 的 GOFusion 漏面从之前共享 C7 轨迹下的 48.83% 降到 4.09%。两次的相机输入机制、自研前端和更新路径都变化了，不能只凭前后差值确认唯一原因。

**算力开销。** 七段自研总时间为 1228.28 秒，对方为 1259.92 秒，其中 420.07 秒用于虚拟左右输入适配和写盘。相减得到 839.85 秒，这是拆分已有时间的估计，不能当作另跑的无适配实验。自研平均每图 31.96 万个高斯，对方 18.48 万。开销和质量均不能归因于 Transformer。这里不含 Jetson 对照。

## 本次比较的范围

本次分别从 RGB-D 运行两个独立进程，各方法自己估计相机、做历史修订、保存高斯地图。两侧不读对方的轨迹，不调用 --gt-poses，不读上轮的 C7 相机。评价器只在运行结束后打开参考。七段来自同一批既有开发序列，按用户要求重新各跑一次，不能由此估计跨种子误差或跨物理空间显著性。

### 两套系统

- **SplatGain** 直接读取实际传感器的彩色与深度图，使用 full 前端。相邻运动、共视窗口、恢复、局部 BA、增量回环、旧图反馈、固定多来源改锚和高斯融合在同一传感器循环内工作。结束后用本次已修订的历史相机做 D5 精修，优化 32 步，每步最多 3 个视角。沿用数值优化基线，不含 Transformer。这是全量反馈前端接入末图优化的结果，与先估 C7 再分别交给两套建图器的实验分开。
- **GOFusion + 虚拟右图** 采用原生 OKVIS 跟踪、回环、最终 BA 和 GOFusion 高斯建图。相同版本的完整积分程序只改了队列结束处理、时间相等边界和计数日志，跟踪算法未替换。深度与法向监督开启，全局优化 20 次。输入适配和跟踪所需的深度完全来自本次传感器观测。

### 为什么需要标出 GOFusion 的输入适配

锁定的 [9b20f36 说明](https://github.com/Bennnoo/GOFusion/tree/9b20f36beeb2fa42d4a5fbaac394582c37e1af5f#readme)中，TUM 示范是给位姿建图。[准备程序](https://github.com/Bennnoo/GOFusion/blob/9b20f36beeb2fa42d4a5fbaac394582c37e1af5f/tools/prepare_tum_rgbd_gtpose.py)将两个灰度通道链接到同一彩色输入。[配置](https://github.com/Bennnoo/GOFusion/blob/9b20f36beeb2fa42d4a5fbaac394582c37e1af5f/config/tum_rgbd/okvis2.yaml)将两台跟踪相机设在同一位置，深度相机专用于建图，IMU 关闭。仅去掉位姿开关是零基线输入，无法给 OKVIS 双目基线提供米制视差。

正式对照采用本项目增加的单帧输入适配。两个同步灰度相机保持平行，右相机沿横轴移 75 mm，真实建图相机仍与左相机重合。用实测深度 Z 和焦距 f 生成视差 f × 0.075 / Z。先将深度图在两维各缩小一半，按最近的有效深度补洞，对视差作空间中值滤波，再投到右图。碰撞时较大视差优先，空隙补齐后重采样当前左图。没有使用相邻或未来观测。右图给特征跟踪使用，建图仍接收原图和原深度。生成、写盘和读取虚拟右图的开销包含在全程计时中。适配产生额外计算和插值误差，无真实右相机提供的新观测。

控制记录在 [input](../results/v3d/input/) 中。desk 关闭外部位姿且复制双路同图，D54 首发 ATE 达 117.63 cm。直接投影不补洞在同一台 D54 为 82.81 cm。工作站 WSL 的独立输入检查中，单帧补洞的误差为 7.89 cm。选择依据包含 desk 开发段，随后固定适配重新计时，不能称为官方 TUM 自主协议或真实双目结果。出现 GPU 争用的运行只用于检查输入与评分路径，不把它们混入正式比较。

### 统一输入与缺失处理

采用注册的 640×480 彩色和深度对，焦距 525，主点 (319.5, 239.5)，深度除以 5000。原编号 39 + 40k 留作评分，不进入两套系统。相同 12028 个非查询时刻用于跟踪。第 0、8、16… 对是预定建图时刻。自研初始融合使用 160×120 的内部下采样，之后仍按全分辨率精修与评价。实际输出、实际积分和缺失时刻另列。GOFusion 的 [XDatasetReader](https://github.com/Bennnoo/GOFusion/blob/9b20f36beeb2fa42d4a5fbaac394582c37e1af5f/okvis_multisensor_processing/src/XDatasetReader.cpp)在最后一项深度输入耗尽时终止。这可能留下末尾几个未输出位置，计入覆盖率，不补最后姿态或伪造额外深度帧。

### 指标

1. 跟踪首发值是每个传感器时间戳第一次交付的估计。GOFusion 的同时间戳重发只保留首条。末态使用两侧各自最后的相机，GOFusion 读取最终 BA 和 GS 后的相机，SplatGain 只覆写有实际锚修订的关键帧，普通帧保留原值。两套首发、末态及动捕共同有位置的时刻作为配对集合。ATE 为相机中心无尺度刚体对齐后的 RMSE。RPE 在相邻配对时刻计算，包含跨缺口的相邻配对。另记录首帧坐标系误差、各自可用时刻 ATE 与输出覆盖率。
2. 末图评分只用每一侧自己的第一个共同有效末态相机和该时刻动捕的相对变换，将参考查询坐标送入各自地图。不使用 ATE 的整条轨迹刚体对齐来提高建图成绩。颜色使用各自的原生渲染器，几何采用统一限幅投影与累计不透明度首次达到 0.5 的深度。保留未限幅读数与同命中集合的加权深度。2 cm 正确率包含漏面，另查共同命中和漏面罚 1 m。
3. 启动至进程退出包括图像解码、虚拟右图生成、定位、更新、回环与末尾优化、保存和自身必要日志。共同的时间戳配对和事后评价不计入。D54 同一 RTX PRO 6000，固定 CPU 12–19，每段只计一个进程，监视到并发 GPU 使用时剔除并重跑。NVML 目标间隔 10 ms，峰值显存减运行前空闲基线，CPU 和峰值 RSS 用 wait4。有效吞吐按实际输出的不同时间戳数除以总时间，不代表限时在线消费帧率。

## 复现运行与核验

运行环境沿用[外部实测](V3C_DESK.md)的 D54 Linux、CUDA 12.8 与独立 GOFusion 运行库。GO 是带有 equal、src 和渲染桥的安装目录，L 是该进程独立使用的动态库路径。PyTorch 2.8、gsplat 1.5.3 与预编译扩展用于自研系统；GOFusion 的 LibTorch 2.7.1 与自研 PyTorch 不在同一进程加载。每次使用新输出目录。命令从仓库根目录执行。首次准备输入的图像字节和 JSON 摘要另存，计时开始后各程序独立读盘。

~~~bash
export PYTHONPATH="$PWD/src:$PWD:$PYTHONPATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export GO L
ulimit -c 0
scenes=(1_desk 1_xyz 1_desk2 1_room 2_xyz 2_desk 3_long_office_household)
mkdir -p work/log
for s in "${scenes[@]}"; do
  python -B experiments/v3d_input.py isolate --root "$TUM/rgbd_dataset_freiburg$s" \
    --out "work/sensors/$s" >"work/log/$s.sha"
done
taskset -c 12-19 python -Bu experiments/v3d_run.py --wait-free
~~~

每段在两个进程均封图后评分。进程运行顺序按序列交替。第一批两个直接投影的外部输出单独移入诊断目录，复跑前不复用其轨迹。异常重跑保留 incomplete 目录。若 GPU 已被其它任务使用，等待单卡空闲后再执行，正式表每段每法仅保留首次合格结果。出现并发的诊断对照不计入主表。

~~~bash
for s in "${scenes[@]}"; do
  root="$TUM/rgbd_dataset_freiburg$s"
  python -B experiments/v3d_track.py "$s" --tum "$TUM"
  python -B experiments/v3d_paths.py "$s" --tum "$TUM"
  python -B experiments/v3d_contract.py "$s" --tum "$TUM"
  python -B experiments/v3d_depth.py "$s" --tum "$TUM" --device cpu --workers 8
  for arm in sg stereo; do
    folder="work/eval/$s/$arm"
    extra=()
    if [ "$arm" = stereo ]; then extra=(env LD_LIBRARY_PATH="$L"); fi
    "${extra[@]}" taskset -c 12-19 python -B experiments/v3c_lens.py --root "$root" \
      --track "$folder/track.csv" --bridge "$GO/official_render.so" --run "$folder" --rgb-only
  done
  python -B experiments/v3d_score.py "$s" --tum "$TUM" --movie
done
~~~

相机、地图与时序哈希及量化结果放在 results/v3d 的对应场景目录中。图像、逐帧地图、外部动态库、私有连接和动画轨迹坐标留在工作目录。离线评分的 CPU 和显卡使用不计为建图耗时。每段动画展示均匀采样的 240 个末图视角、共同轨迹时刻和全部可评分留出视角。原图和两张渲染图在同一时刻展示，播放节拍不代表实测帧率。

~~~powershell
python -B experiments/v3d_verify.py --out results/v3d
python -B experiments/v3d_table.py --fonts "$Fonts" --out work/v3d
./experiments/v3d_voice.ps1 -Output work/v3d/speech
python -B experiments/v3d_film.py --fonts "$Fonts" --out work/v3d --scenes 1_desk 1_xyz 1_desk2 1_room 2_xyz 2_desk 3_long_office_household --finish
~~~

每段的本地子目录放置对应 paths.npz、rgb.mp4、error.mp4 及 verified.csv。视频为 24 fps，每段前 10 秒同角度回看，接着 8 秒独立轨迹，最后 8 秒留出深度标签。完整单表由数值记录重新生成。
