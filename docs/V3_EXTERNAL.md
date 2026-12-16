# 外部方法实跑与口径

## GOFusion

本机 WSL 的 GeForce RTX 5080 Laptop 独立运行 [GOFusion](https://github.com/Bennnoo/GOFusion/tree/9b20f36beeb2fa42d4a5fbaac394582c37e1af5f)，原仓库源码干净。组合程序按[项目许可证](https://github.com/Bennnoo/GOFusion/blob/9b20f36beeb2fa42d4a5fbaac394582c37e1af5f/LICENSE)用于非商业科研评估。原程序使用上游构建，完整积分变体沿用 [S8 诊断构建](S8_EXTERNAL.md)，即等待队列排空和保留同时间戳。两种程序均接受 RGB-D。rgb 关闭几何监督，dn 开启深度与法向监督。点、颜色和优化器完全隔离。

- [原生脚本记录](../results/v3/external/official.csv)使用作者的全时间轴、深度时间插值轨迹、原内参与全局后处理。fr1/desk 处理 573 帧、450 关键帧、237677 点。上游记录处理 123.37 s，其中全局 32.82 s。不能与稀疏留出表横比，也不将程序内部的平均 FPS 当整条链路。
- [desk 留出汇总](../results/v3/external/mapping.csv)与[逐视角](../results/v3/external/views.csv)在同样 573 对中每 8 对取 1 张写图，每 40 对末张留出。给定轨和已封存的 SplatGain C0 自主轨分别作为外部映射输入。两者都通过上游给位姿接口，不是 GOFusion 自主 SLAM。RGB 与深度沿用原生 PNG，深度码除 5000，统一焦距 525，传入 RGB 时间，保留外部近远裁剪。原程序每次计数 71/72，完整积分版逐包核对 72/72。[回执](../results/v3/external/receipts.json)含二进制、配置和 PLY 摘要。原版没有逐包日志，不能从少一次积分推断丢帧身份。
- post 为 0 时关闭末尾全局优化，1 时保留上游全局优化。4 种二进制和监督组合 × 两种轨迹 × 两种后处理共 16 个独立进程。每张图用原生球谐渲染桥读颜色，检查重载与外部程序保存的建图视图，另用统一的 Tiled 读首次累计不透明度达到 0.5 的深度。raw 和 bounded 共享同一张 PLY，只换[几何投影](V3_MAP.md)。颜色指标使用全图。LPIPS 用 squeeze v0.1。独立程序的曝光、颜色和渲染实现与自研不同。
- desk 给定轨、完整积分、DN 加全局精修为 15.797 dB、SSIM 0.5723、LPIPS 0.3930。该图原几何读出 L1 38.63 cm，限制投影导数后为 15.03 cm。相同限幅读出下，[自研 D0 和 D5 第 32 步](../results/v3/joint/mapping.csv)分别 8.12 和 4.39 cm，颜色 14.54 和 16.76 dB。D0 少 1.26 dB，D5 多 0.96 dB。外部约 12.28 万点，自研 19.86 万点。自估相邻轨同样读出下，D5 颜色 11.40 dB，完整积分 DN 精修 11.58 dB。该结果高度依赖位姿与后处理。不同设备、点量与耗时，不能论证同资源胜负。
- 单独记录第一次传入自主轨时的依赖失败。原校验函数间接导入了训练模块。将时间戳验证移到不依赖 torch 的数据接口后再跑全组。外部程序的原生动态库和网络分开进程加载，避免运行时冲突。

在已按上游说明编译的 Linux 环境，设 INSTALL 为安装根目录、TUM 为原始数据根、APP 为外部修正构建路径、BRIDGE 为已有的外部原生 RGB 渲染桥。所有输出使用独立新目录。桥的接口见 [S0](S0_EXTERNAL.md)，外部依赖不随仓库分发。

~~~bash
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
root="$TUM/rgbd_dataset_freiburg1_desk"
BUILD="$INSTALL/build" OUT="$RUNS/native" bash "$INSTALL/src/GOFusion/scripts/bash/datasets/tum_rgbd/run_tum_rgbd_gtpose.sh" "$root" --headless
python -B experiments/s8_trace_build.py --install "$INSTALL" --target "$APP" --drain --include-equal
for name in given adj2 refined tracked_refined; do
  opts=()
  case "$name" in adj2|tracked_refined) opts+=(--track work/base/desk_40/track.csv) ;; esac
  case "$name" in refined|tracked_refined) opts+=(--refine) ;; esac
  python -B experiments/v3_external.py --root "$root" --install "$INSTALL" --corrected "$APP" --output "$RUNS/$name" "${opts[@]}"
  python -B experiments/v3_external_read.py --root "$root" --runs "$RUNS/$name" --bridge "$BRIDGE" --device cuda --gallery "$GALLERY/$name"
  python -B experiments/v3_external_read.py --root "$root" --runs "$RUNS/$name" --bridge "$BRIDGE" --device cuda --bounded
done
python -B experiments/v3_external_collect.py --root "$root" --source "$RUNS" --gallery "$GALLERY" --output "$RESULT" --runs given adj2 refined tracked_refined
~~~

## SplaTAM

D54 通过官方学术加速访问 GitHub 超时。由本机从上游只取所需源码，在 D54 独立编译 [SplaTAM da6bbcd](https://github.com/spla-tam/SplaTAM/tree/da6bbcd24c248dc884ac7f49d62e91b841b26ccc) 指定的 [深度光栅器 cb65e4b](https://github.com/JonathonLuiten/diff-gaussian-rasterization-w-depth/tree/cb65e4b86bc3bd8ed42174b72a62e8d3a3a71110)。主体为 BSD-3-Clause，渲染组件另受其许可限制。使用作者 TUM 第 0 场景，跟踪 200 步、建图 30 步、窗口 20、关键帧间隔 5、种子 0，自主轨。作者的配对、内参、裁剪、建图视角与 LPIPS AlexNet 口径单列。关闭外部日志传输，开启每 100 帧存档。修复输出名与同名启动器冲突，用 NumPy 2 的 str_ 兼容原读取器。六帧功能检查和全长运行分开保存。

~~~bash
# 在 SplaTAM 源码根运行，SPLATGAIN 指向本仓库
export TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=2 WANDB_MODE=disabled MPLBACKEND=Agg
export TUM OUT
ARM=full FRAMES=-1 GT=0 python -Bu scripts/splatam.py "$SPLATGAIN/experiments/v3_splatam_config.py"
~~~

## 其他候选

| 官方源 | 依赖和原始协议 | 本轮状态 |
|---|---|---|
| [Photo-SLAM](https://github.com/HuajianUP/Photo-SLAM) | GPL-3.0，C++、LibTorch、CUDA 和 ORB-SLAM3。作者 TUM 评估要求校准文件及相应去畸变 | 检查构建和输入要求，未列实测 |
| [MonoGS](https://github.com/muskie82/MonoGS) | Imperial College 专用许可，Python、CUDA 子模块和独立 RGB-D YAML | 阅读许可与配置，不代用户接受额外条款 |
| [RTG-SLAM](https://github.com/MisEty/RTG-SLAM) | GPL-3.0，ORB-SLAM2 Python 绑定、3DGS 扩展，独立单多进程启动和评估 | 未列实测 |
| [GS-ICP SLAM](https://github.com/Lab-of-AI-and-Robotics/GS_ICP_SLAM) | MIT 主体，另有 fast_gicp、光栅器和最近邻扩展，TUM 限速和不限速入口分开 | 未列实测 |

[论文口径和独立引文数值](V3_VALIDATION.md)保持单列，均不用于填补未运行单元。

## 同帧组中止及重开帧诊断

新增 [xyz](../results/v3/external/1_xyz/mapping.csv)、[desk2](../results/v3/external/1_desk2/attempts.csv) 和 [room](../results/v3/external/1_room/attempts.csv)。保留精修，按原生监督开关和给定、C0 封存轨执行。desk2 中给定轨只在 77 个关键帧有参考，C0 仅在 59 个关键帧有姿态，跨轨不能比较输入效率。每个轨内对照的写入时刻相同。

| 序列 | 原版与完整积分版 | 额外诊断 | 几何限幅、DN、给定轨的读数 |
|---|---|---|---|
| xyz | 8/8 成功 | 未加重开帧 | 完整积分版 19.27 dB、LPIPS 0.222、L1 5.34 cm、2 cm 47.20% |
| desk2 | 8 次首次启动仅 1 次成功，再跑给定的 4 次也全部失败 | 4/4 成功 | 重开帧 10.58 dB、LPIPS 0.563、L1 48.24 cm、2 cm 7.10% |
| room | 0/8 成功 | 4/4 成功 | 重开帧 7.47 dB、LPIPS 0.616、L1 36.26 cm、2 cm 3.89% |

19 次失败的原日志均显示附加图像数据时帧对象不存在。给定位姿模式仍需经过前端状态回调。逐项检查 SubmappingInterface.cpp 后，在已修正积分的独立诊断构建中增加一项干预。当已给定位姿、阻塞模式处理同一状态下的额外包且帧为空，才用当前状态重新分配帧。未改外部工作树、原二进制或自研系统。诊断版 8 次均逐包核对通过，其中 7 次重新开帧 1 次，room 的自估轨 DN 有一遍未触发。调度存在波动，不能把每次成功都归因于改动。能够处理完所有包不保证关键帧覆盖或子图正确。尤其 room 漏面接近一半，须保留原版失败和独立变体，不能直接充当同资源论文结论。

~~~bash
python -B experiments/v3_external_recover.py --install "$INSTALL" --target "$REOPEN"
python -B experiments/v3_external.py --root "$root" --install "$INSTALL" --corrected "$REOPEN" --output "$runs" --refine --reopen-only
~~~

读取时沿用上一节的两次原生复核，加 --keep-failures 保留部分失败组中实际存在的地图。全部失败的组仅保留回执。v3_external_collect.py 对每一序列独立使用 --runs 传该序列各次目录名，重开帧目录以 _reopen 结尾，合并失败与评分。四条 fr1 共 52 次稀疏启动，33 次成功、19 次失败，另有原生全序列。外部单次质量没有重复试验置信区间。

## SplaTAM 同输入留出复测

使用上游地图优化，另将 72 张写图传感器包和已给定的 72 个姿态导为单独清单，排除全部 14 张查询。第二组把相机换成 C0 跟踪的 72 个值。两组都通过 use_gt_poses 固定写图相机，原生全流自主跟踪另表。加载保存的各向同性高斯，核对焦距和所有写图相机，计算 W2C 与输入 C2W 乘积相对单位矩阵的最大分量差，均小于 3.2×10⁻⁷。使用公共 Tiled 的三通道颜色和首命中深度，区别于上游训练视角的加权评价。

| desk，原投影 | 点数 | PSNR dB | LPIPS↓ | 命中 L1 cm↓ | 2 cm % | 过近 %↓ | 漏面 %↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| [SplaTAM 给定](../results/v3/external/splatam/supplied/summary.csv) | 1246057 | 16.54 | 0.266 | 4.74 | 61.28 | 3.80 | 0.68 |
| [SplatGain D5 给定](../results/v3/joint/mapping.csv) | 198577 | 16.71 | 0.303 | 4.43 | 63.26 | 3.99 | 0.48 |
| [SplaTAM C0](../results/v3/external/splatam/c0/summary.csv) | 1181080 | 12.19 | 0.412 | 7.53 | 43.24 | 5.61 | 2.24 |
| [SplatGain C0 快速融合](../results/v3/bench/mapping.csv) | 209788 | 12.35 | 0.452 | 9.39 | 26.77 | 15.39 | 1.46 |

原投影下，自研给定轨训练视角以外的深度略好、过近和感知距离略差。C0 用同一相机输入，SplaTAM 深度明显领先。D5 在 C0 上的 2 cm 只有 20.73%。这组只匹配相机、输入和查询，资源和迭代策略不相同。SplaTAM 上游 eval 报出的两组 0 ATE 只是收到指定姿态，不能当跟踪成绩。

在已装好依赖的两个独立环境中依次执行。给定用空的附加参数，自估轨加 --track work/base/desk_40/track.csv 并换新目录。

~~~bash
export PYTHONPATH=src:.
python -B experiments/v3_splatam_pair.py --root "$root" --target "$TARGET"
(cd "$SPLATAM" && TUM="$TARGET" OUT="$TARGET" SENSOR_YAML="$TARGET/sensor.yaml" ARM=supplied GT=1 FRAMES=-1 WANDB_MODE=disabled python -Bu scripts/splatam.py "$SPLATGAIN/experiments/v3_splatam_config.py")
python -B experiments/v3_splatam_pair.py --root "$root" --target "$TARGET" --params "$TARGET/desk_supplied/params.npz"
~~~

## SplaTAM 原生 desk 全流完成

D54 在官方 TUM 配置的自主模式下结束，进程退出码 0，最终保存 971652 个高斯和 592 个估计相机。未经删帧重选。原实现读传感器的配对和内参有别于本项目。作者的 [TUM 加载器](https://github.com/spla-tam/SplaTAM/blob/da6bbcd24c248dc884ac7f49d62e91b841b26ccc/datasets/gradslam_datasets/tum.py)允许最近邻配对并限制帧间距。复算相机与保存的参考逆矩阵相乘，最大元素偏差 4.55×10⁻⁷。

需要区分三种读数。

- [原生日志复算](../results/v3/external/splatam/official/native_summary.csv)重现打印值 3.35 cm。[原脚本](https://github.com/spla-tam/SplaTAM/blob/da6bbcd24c248dc884ac7f49d62e91b841b26ccc/utils/eval_helpers.py)对世界到相机的平移列求刚体对齐后的平均范数。把每个完整矩阵取逆后，按相机中心做 SE(3) 无尺度配准和均方根，得到 1.91 cm。
- [时间戳交集](../results/v3/external/splatam/official/common_motion.csv)只用双方都有的同 RGB 和深度时间戳，549 对。按同一份 TUM 参考，C0 与 SplaTAM 的 ATE RMSE 分别为 7.07、1.89 cm，相邻匹配平移 RPE 为 8.52、8.88 mm。两系统此前处理过的历史不同。仍不能视为输入和资源完全相同。
- [上游视角列表](../results/v3/external/splatam/official/native_views.csv)按 eval_every=500 只有索引 0 和 499 两帧，均参与建图。21.76 dB、MS-SSIM 0.850、LPIPS AlexNet 0.242 是对深度有效区加掩膜后的原生汇总。深度项源码先逐像素取平方根，实际与绝对值相同。两张表均值 3.03 cm，不用于代替 14 张留出图。

~~~bash
python -B experiments/v3_splatam_full.py --root "$root" --source "$OUT/desk_full" --base work/base/desk_0/track.csv --output "$RESULT/full"
~~~
