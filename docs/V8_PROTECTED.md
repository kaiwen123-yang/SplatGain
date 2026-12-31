# SplatGain v8　保护后的联合更新复跑

[预发布页](https://github.com/kaiwen123-yang/SplatGain/releases/tag/iros-v8-protected-20261231) · [下载 odds 11](https://github.com/kaiwen123-yang/SplatGain/releases/download/iros-v8-protected-20261231/SplatGain-v8-odds11.npz) · [实验说明](V8.md) · [模型清单](../results/v8/protected_inference.csv) · [两次原始输入](../results/v8/protected_replay.csv) · [重新评分](../results/v8/protected_read.csv) · [早一版 joint 11](V8_REPLAY.md)

此处为 odds 11。原有 joint 11 使用较早的结构和不同的写图顺序。请按各自页面选择权重和入口。两种模型都只使用 J. Sturm、N. Engelhard、F. Endres、W. Burgard 和 D. Cremers 的 [TUM RGB-D Benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) 的三个训练序列，即 freiburg2_xyz、freiburg2_desk 和 freiburg3_long_office_household。原始数据见[论文](https://cvg.cit.tum.de/_media/spezial/bib/sturm12iros.pdf)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 署名。训练使用抽样、调整分辨率、相机估计、从 RGB-D 构造高斯和监督信号。发布的网络不含图像、相机、地图、路径、训练状态或优化器。物体、ETH3D 和走廊没有进入该模型的训练。

## 入口

在含有本页的正式源码检出根使用 Linux。已试验 CUDA 12.8、PyTorch 2.8.0+cu128、Python 3.12、NumPy 2.3.2、SciPy 1.16.3、gsplat 1.5.3 及对应 CUDA 扩展。需要支持 BF16 的 GPU，编译需要 OpenCV 4 开发库、libpng、OpenSSL 开发库、C++17、OpenMP、pkg-config 和 nvcc。生成读回图片另需 Pillow。首次编译依赖和下载权重不计为单次建图推理时间。以下示例从已解压的 [fr1/desk](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download) 开始。请给构建设置独立新目录，已有构建可复用，不能覆盖正式实验。

```bash
set -eu
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export SG_RUN="$PWD/work/protected-example"
export RGBD="$PWD/data/rgbd_dataset_freiburg1_desk"
export FILE="SplatGain-v8-odds11.npz"
export HASH="8f0fc69aa22a1fc9f16d6657b20a80f94afdb801851771a9fce758d0ec2953df"
mkdir -p "$SG_RUN"
gh release download iros-v8-protected-20261231 --repo kaiwen123-yang/SplatGain \
  --pattern "$FILE" --dir "$SG_RUN"
python -B -m experiments.v8_protected_release --check "$SG_RUN/$FILE"
bash experiments/v8_native_build.sh
python -B -m splatgain.v8_deploy --input "$RGBD" --destination "$SG_RUN/desk" \
  --native "$SG_RUN/compact_native" --kind odds --weights "$SG_RUN/$FILE" --sha256 "$HASH" \
  --threads 16 --workers 4 --chunk 32 --color-batch 2
python -B -m splatgain.v8_read --field "$SG_RUN/desk/0000/field.bin" \
  --cameras "$SG_RUN/desk/0000/tracker/mav0/gt_trajectory.csv" \
  --index 0 --out "$SG_RUN/first-view"
```

只检查权重可用 Python 3.11 以上和 NumPy。应为 170,509,480 字节，101 个 float32 数组和 42,620,266 个参数。三个训练阶段各为 1,440、480、480 次更新。上述下载用 GitHub CLI，也可以从对应预发布页取得同名附件，校验后再用。文件解析禁用 pickle。

## 数据与输出

仅接收彩色与深度已配准的 TUM 格式 RGB-D。这里输入为 640×480、焦距 525、主点 (319.5,239.5)、深度单位 1/5000 m。读取 rgb.txt、depth.txt 与对应 PNG，按时间成对后从 0 编号。跟踪每 4 帧，制图每 8 帧。写入只取两个方向上 1、5、9 等像素。该路径不使用探测时刻 39、79、119 等的传感器图，不输入运动捕捉轨迹。其它硬件需要单独校准。若失跟使实际写入数低于计划值，部署程序会拒收该段，不能自动换帧。该限制在原始四段上没有触发，不能外推到所有数据集。

- 预期 desk 72 次准入，旧点 64,453，新点 24,967，输出 1,788,548 字节。相机表文件名沿袭旧软件，内容为估计的输入轨迹。上面的读回只用地图和一个相机，生成 rgb.png 和以米为单位的 depth_m.npy。该图属于输入侧检查。
- 独立查询用另外 14 个相机，总有效深度数 3,208,480。两次新进程均在 10 cm 达到 2,762,563，2 cm 达到 1,592,979。两次文件摘要不同，PSNR 也有末位差别。正式计时以[进程和资源计量](../results/v8/deployment.csv)以及[同图读回](../results/v8/deployment_score.csv)为准。这里只核验公开数组能驱动完整流程。
- 不加载网络时改用 `--kind none`，并移去权重和摘要选项。仍保留相同提名、自由空间保护、一次颜色更新和相同输出格式。此配置是机制对照。
- 当前版以批内相机增量控制高斯位置与光学参数，未接管跟踪器的实际轨迹。工作站比较无法证明板端吞吐、导航准确性或跨场地重访表现。
