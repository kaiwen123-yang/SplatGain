# SplatGain 与 GOFusion 同机建图对照

2026-12-16 北京时间 · [现行规划](IROS_SYSTEM.md) · [四轮合计与范围](../results/v3c/desk/summary.csv) · [八次运行](../results/v3c/desk/runs.csv) · [逐视角](../results/v3c/desk/views.csv) · [积分与配置摘要](../results/v3c/desk/receipt.json)

## 比较范围

v3c 是这一组实验的代号。考察真实 TUM fr1/desk 沿同样的相机轨迹建图、得到的末图以及渲染开销。参照[此前七段 TUM 自估轨主表](V3_REPORT.md)，选平均限幅命中 L1 最低的 C7+D5 32 步作为自研代表。C7 用旧视角重定位，D5 用多视角支持与优化器对整段末图做可见性感知精修。它没有调用学习更新器。这个选择按此前跨段汇总固定，未从本轮四次重复中挑图。

对手是 [GOFusion 9b20f36](https://github.com/Bennnoo/GOFusion/tree/9b20f36beeb2fa42d4a5fbaac394582c37e1af5f)，用[保留同时间戳并排空积分队列的构建](../experiments/s8_trace_build.py)，开启深度与法向监督、20 次全局高斯优化。独立可执行程序，无地图或权重互传。未修改的原版另跑一次，送入 72 张，保存 71 张。不知道具体缺哪一张，原版不并入 72/72 主表。完整积分版每次都验证 72 个返回时间戳和 72 个实际积分事件。关闭两边不需要的演示与调试输出。GOFusion 关闭额外渲染 PNG、预览、网格和 Fisher 导出，保留原生子图、合并 PLY 等程序内部输出。

**双方共用 SplatGain 已经估计的 C7 轨迹。** 573 个 RGB-D 对从第 39 对起每隔 40 对留出一张，共 14 张。其余 559 对产生轨迹，按原始编号 0、8、16…568 取 72 对建图。向两边传同一份时间、四元数、平移、彩色和深度 PNG，确认输入联合哈希逐轮一致。外部 --gt-poses 表示接收外部相机，传入的数值不来自动捕。参考轨迹只在封图后使用，从第一个参考建立共同坐标。只计建图阶段，不比较两套各自的实时跟踪能力。

## 结果与限制

- **几何。** SplatGain 与 GOFusion 命中深度平均绝对误差分别 7.33 和 17.65 cm，2 cm 正确率 29.71% 和 11.53%。[共同命中](../results/v3c/desk/paired.csv)是同轮同视角双方都有深度的位置，误差分别 7.16 和 17.42 cm，4 轮 × 14 个视角均为自研较低。56 条记录包含重复测量，只有 14 个不同视角。两边仍有不少大误差。
- **颜色。** 双方使用本方法的渲染器。自研用 gsplat 的 RGB 输出，GOFusion 用独立原生桥重载 PLY 并计算相机相关球谐。预检中重载桥与程序额外保存的第 0、36、71 个建图视图逐像素比较，最大平均绝对差 0.00031 个 RGB8 灰度级。全图 PSNR 相差 0.044 dB，SSIM 分别 0.4795、0.4525，LPIPS Squeeze v0.1 分别 0.3755、0.4470。两边都有模糊和重影。
- **读出敏感性。** 主表按统一限幅投影、前向累计不透明度首次达到 0.5 的中心深度。每轮每法 3,208,480 个有效深度像素，正确率分母含漏面，边缘另按实测深度边缘数。缺失罚值给每个漏面计 1 m。换成[相同命中位置的归一化深度矩](../results/v3c/desk/mean_depth.csv)，平均绝对误差 7.22 和 17.21 cm。若完全关闭限幅，按[原始投影](../results/v3c/desk/raw.csv)为 7.39 和 49.61 cm。后者对画外足迹敏感，不能作为主表放大差距。以上几何均在统一评估器测量，没有声称为外部论文原生指标。
- **时间。** NVIDIA RTX PRO 6000 Blackwell Server Edition，Xeon Platinum 8470Q，双方限定同一 8 个逻辑 CPU，单一 GPU 计算进程。分别预跑一次，正式顺序为 SG、GO、GO、SG、GO、SG、SG、GO，分别代表 SplatGain 和 GOFusion。进程外按单调时钟从启动到保存结束退出，包含各自依赖加载、图像解码、融合、全局末图优化和程序固有导出，不含预生成轨迹、共享输入打包与离线评分。中位数 7.27 和 14.46 秒。每次建图吞吐量为 72 除以该次墙钟时间，不能作为相机连续跟踪帧率。
- **渲染。** [逐视角耗时](../results/v3c/desk/render.csv)在末图常驻显卡后预热 10 次，再按相同顺序从 573 个参考相机输出 RGB8 到主机。计入每个调用的相机设置和主机取回，不含写文件。各次 P50 再取四轮中位数为 2.017 和 1.967 ms，GOFusion 略快。视频采用首轮的全部 573 个连续回看视角，部分画面用于建图，评分只用 14 个留出视角。
- **资源。** [显卡占用记录](../results/v3c/desk/memory.csv)由 NVML 目标间隔 10 ms 采样，峰值减进程启动前空闲占用，短于采样间隔的峰值可能漏记。RSS 和累计用户态加内核态 CPU 时间来自 wait4。自研建图显存增量中位低 352 MiB，进程内存低约 891 MiB。末图数量 192919 和约 123892 个，点数多 55.7%。单份 NPZ 和合并 PLY 字段不同，文件大小不代表运行内存或整体存档开销。

共同相机内参为 525、525、319.5、239.5，源深度除以 5000。输入、最终优化的图像和评估均为 640×480。两套方法各自的处理方式保留。自研初始融合以 160×120 采样，随后在全分辨率下优化，首帧后最多新增 3072 个高斯。外部程序保留其原生筛选、裁剪、内部关键帧决策和输出。四轮速度及资源取中位数，精度取各轮按总像素汇总指标的平均。硬件相同，程序内部计算量不同。这是一条开发序列、一个跟踪前端下的末图比较。不能把结果外推至其它办公室、未知位姿的全系统或 Jetson。

## 复现

在 [D5 环境](V3_MAP.md)和 [GOFusion 独立构建](V3_EXTERNAL.md)基础上运行。D54 使用 PyTorch 2.8.0、CUDA 12.8、gsplat 1.5.3。GOFusion 独立进程加载其配套 LibTorch 2.7.1+cu128 和 OpenCV 4.10 及依赖。GO 的 build、equal 目录为原版和完整积分版本的应用及词表，src/GOFusion/config 保留配置模板。L 为外部程序和原生渲染桥的运行库搜索目录。模型程序不得混用两个 LibTorch。首次缺 libtorch_cuda_linalg.so 曾引起占据图回退，新增校验禁止将零点地图计为成功。T7 为已封存的 desk C7 传感器轨迹。环境变量使用绝对路径以兼容独立子进程。

~~~bash
export PYTHONPATH="$PWD/src:$PWD:$PYTHONPATH" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
args=(--root "$TD" --track "$T7" --install "$GO" --libraries "$L")
for m in sg go; do
  taskset -c 12-19 python -B experiments/v3c_duel.py "${args[@]}" --mode check --order "$m" --out "$D/warm_$m"
  envs=()
  if [ "$m" = go ]; then envs=(env LD_LIBRARY_PATH="$L"); fi
  "${envs[@]}" taskset -c 12-19 python -B experiments/v3c_lens.py --root "$TD" --bridge "$BRIDGE" --run "$D/warm_$m/00_$m"
done
taskset -c 12-19 python -B experiments/v3c_duel.py "${args[@]}" --out "$D/measured"
for folder in "$D"/measured/??_*; do
  envs=()
  case "$folder" in *_go) envs=(env LD_LIBRARY_PATH="$L");; esac
  "${envs[@]}" taskset -c 12-19 python -B experiments/v3c_lens.py --root "$TD" --bridge "$BRIDGE" --run "$folder"
done
python -B experiments/v3c_score.py score --root "$TD" --runs "$D/measured" --out "$D/scores"
python -B experiments/v3c_score.py movie --root "$TD" --runs "$D/measured" --out "$D/footage"
taskset -c 12-19 python -B experiments/v3c_duel.py "${args[@]}" --out "$D/original" --order original
python -B experiments/v3c_depth.py --root "$TD" --runs "$D/measured" --out "$D/scores/mean_depth.csv"
~~~

[表格](../experiments/v3c_table.py)只读仓库实测数字。[影片](../experiments/v3c_movie.py)使用本地保存的第一组轨迹图像和逐像素标签。将 footage 放在工作输出目录下，制作时使用中文字体、Pillow、OpenCV、FFmpeg 和系统中文语音。单独生成表格时无需影片依赖数据。

~~~powershell
python -B experiments/v3c_table.py --fonts "$Fonts" --out work/v3c
./experiments/v3c_voice.ps1 -Output work/v3c/voice
python -B experiments/v3c_movie.py --fonts "$Fonts" --out work/v3c
~~~
