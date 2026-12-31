# SplatGain v8　从 TUM RGB-D 重建并重读一张地图

[下载权重](https://github.com/kaiwen123-yang/SplatGain/releases/download/iros-v8-20261231/SplatGain-v8-joint11.npz) · [预发布页](https://github.com/kaiwen123-yang/SplatGain/releases/tag/iros-v8-20261231) · [对应源码](https://github.com/kaiwen123-yang/SplatGain/tree/b79b1f857b389ad0211f6cd3de514b6dc128a795)

发布时以 170,472,342 字节、100 个数组、清单摘要和公开状态下的实际下载回读一致为准。若只做验证，无需安装训练环境。Python 3.11 及以上和 NumPy 可运行 `python -B -m experiments.v8_release_check 文件路径`。

这是 2026 年 12 月 31 日的研究预发布流程。[权重清单](../results/v8/inference.csv) · [原始重建复查](../results/v8/inference_read.csv) · [冷启动和限制](V8.md) · [逐视角正反例](../results/v8/figures/README.md)

导出的是第 16 至 19 节的 joint 11，经过 1,440 次公开窗口训练和 480 次可微渲染更新。参数共 42,611,050 个，存为 100 个 float32 数组。不含推理代码、相机、传感器数据、优化器或地图。与后续物体支撑面训练和按相机编号共享的模型不同。权重只来自 TUM 的 freiburg2_xyz、freiburg2_desk 和 freiburg3_long_office_household 对应的拟合窗口。训练对象和 VisTa3D 留出组均不进入这个导出。来源为 J. Sturm、N. Engelhard、F. Endres、W. Burgard、D. Cremers，[TUM RGB-D Benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)，[原文](https://cvg.cit.tum.de/_media/spezial/bib/sturm12iros.pdf)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。对配准图像做了抽帧、下采样、射线构造与模型训练。

## 环境和输入

已使用 Linux、CUDA 12.8、PyTorch 2.8.0+cu128、NumPy 2.3.2、SciPy 1.16.3、gsplat 1.5.3、Pillow 和支持 BF16 的 NVIDIA 工作站。原生部分需要 nvcc、支持 C++17 的 g++、OpenMP、pkg-config、OpenCV 4 开发库、libpng 和 OpenSSL 开发库。示例输入为解压后的 [fr1/desk](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download)，含 rgb.txt、depth.txt 和相应图像。当前入口只接收已对齐的 640×480 TUM 格式，焦距 525，主点 (319.5, 239.5)，深度单位 1/5000 m。请勿把其它相机的图像直接当此格式。实际传感器需要另行做内参和时间配准。

在对应版本的仓库根目录运行。SG_RUN 指向新的构建目录。已在运行的开发环境另有它自己的 SG_RUN，请在独立终端使用下面这个例子。执行不会上传、删除或自动重训。

```bash
set -eu
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export SG_RUN="$PWD/work/replay-v8"
export RGBD="$PWD/data/rgbd_dataset_freiburg1_desk"
mkdir -p "$SG_RUN"
export MODEL="$SG_RUN/SplatGain-v8-joint11.npz"
export HASH="606de19b752c01d2b1fce6c3fc03d0b79571ebfe4b461be8e42248f4619c9c82"
gh release download iros-v8-20261231 --repo kaiwen123-yang/SplatGain \
    --pattern SplatGain-v8-joint11.npz --dir "$SG_RUN"
python -B -m experiments.v8_release_check "$MODEL"
bash experiments/v7_stream_build.sh
python -B -m splatgain.v8_stream --input "$RGBD" \
    --destination "$SG_RUN/example" --native "$SG_RUN/stream_native" \
    --weights "$MODEL" --sha256 "$HASH" --kind joint --mode learned \
    --width 640 --limit 0 --cap 0 --threads 12
```

权重包应为 170,472,342 字节。已有经核验的权重或构建产物可复用，省略对应下载或编译命令。程序拒绝将新结果写入已有目的目录。若通过浏览器手动取得附件，放到 MODEL 对应位置即可。全部命令基于仓库源码树。

## 脱离传感器重读

```bash
python -B -m splatgain.v8_read \
    --field "$SG_RUN/example/0000/field.bin" \
    --cameras "$SG_RUN/example/0000/tracker/mav0/gt_trajectory.csv" \
    --index 0 --out "$SG_RUN/first-view"
```

输出 rgb.png 和按米计的 depth_m.npy，非覆盖处置零。相机表文件名沿用前端命名，是系统估计的位姿。只读地图和所选相机即可出图。重读不加载模型，不用原始 RGB-D。这张第一写入相机的图是运行检查，独立评分使用不同的 14 幅图。两次从头构建都准入 72 次，第一层 64,453 个点、第二层 106,347 个点。两次相机相同，独立读回分别为 2,797,008 / 3,208,480 与 2,797,006 / 3,208,480。量化与浮点差别可改变低分决策和地图摘要。推理文件逐数组相同，不保证重编译得到逐字节相同的动态库或终图。

## 版本和成本

- 原始四段计时来自训练终点的原始权重表示和当时的构建，本页 NPZ 使用相同的参数数组并额外检查格式。这里的单段示例和清单校验不能直接引用四段速度。
- 第 21 节 all 使用同样的输入范围，coarse 用 160 网格。第 28 节的 detail 另使用 `--lean --width 640 --limit 16 --cap 8 --ratio .65`，只在提名阶段限额。对照的 GOFusion 必须独立运行。
- 完整输出目录可能含可逆地图、轨迹及跟踪中间文件，按原始数据许可管理。无人机、NX、真实机器人和持续在线延迟尚无本版验收。
