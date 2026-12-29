# SplatGain v7 独立推理

以下先保留发布时的单段命令，再给出[多段复用推理进程](#多段复用推理进程)的入口。两套构建和输出路径不同。

[下载已验证推理文件](https://github.com/kaiwen123-yang/SplatGain/releases/download/iros-v7-20261229/v7_anchor_joint_11.npz) · [发布页](https://github.com/kaiwen123-yang/SplatGain/releases/tag/iros-v7-20261229) · [精确源码版本](https://github.com/kaiwen123-yang/SplatGain/tree/dd2c156c6a22bdb47bc2ed864a366e04e7fff9a3)

[研究边界](V7.md) · [运行入口](../src/splatgain/v7_service.py) · [权重身份](../results/v7/inference.csv) · [实测读回](../results/v7/example.csv)

这是第二批 AnchorUpdate 的 joint 11 推理文件，42,906,864 参数。研究对照中的第三、第四批仍单独评估。该入口接收 TUM 格式的已配准 640×480 RGB-D，使用每四个匹配位置估计相机、每八个写图、每四十个的最后一个位置不参与跟踪或建图。默认深度单位为 1/5000 m，针孔焦距 525，主点 (319.5, 239.5)。不能直接套到相机内参、深度单位或图像配准不同的设备。一次调用重建一个序列。未做 NX 验收。

## 材料和来源

- 下载本次研究推理包内的单个 `v7_anchor_joint_11.npz`。仅含 110 个命名 float32 数组，无 Python 对象、输入图像、地图、轨迹、优化器或环境文件。大小 171,656,834 字节。SHA-256 见下方命令。程序先核对摘要，再以 `allow_pickle=False` 打开并核对张量名称、类型和形状。
- 本项目的自研主干来自[已公开 AU 模型的同一训练终点](../results/v3aw/au_weights_11.csv)。本轮仅用 freiburg2_xyz、freiburg2_desk、freiburg3_long_office_household 的 72 个 TUM 窗口及计算生成的扰动拟合。出处为 J. Sturm、N. Engelhard、F. Endres、W. Burgard 和 D. Cremers 的 [TUM RGB-D Benchmark](https://webshare.cvg.cit.tum.de/g/rgbd/dataset/)，原作者的[项目论文](https://www.cvg.cit.tum.de/_media/spezial/bib/sturm12iros.pdf)说明数据的 Creative Commons 署名许可。这里提供学习得到的权重，数据请从原作者获取。私人走廊、ETH3D、VisTa3D 与六个新测试片段均未用于拟合这份权重。
- D57 验证环境为 Linux、NVIDIA CUDA 12.8、PyTorch 2.8.0+cu128、gsplat 1.5.3、NumPy 2.3.2、SciPy 1.16.3、OpenCV Python 4.12.0。原生程序需要 g++、OpenMP、pkg-config、OpenCV 4 开发包、nvcc、libpng 和 libcrypto。需要支持 BF16 的 GPU 及工作正常的 gsplat CUDA 后端。只核对了上述机器，不保证其他编译器、驱动或 GPU 逐位一致。

## 编译与建图

在仓库根执行。先将 `SEQUENCE` 设为解包后的 TUM 序列目录，将 `WEIGHTS` 设为上述 NPZ 文件。把 `BUILD` 和 `OUTPUT` 分别设为有写权限的独立构建目录和不存在的结果目录。不要用现有实验目录作输出。前两条编译命令只在新构建目录各运行一次。

```bash
export SG_RUN="$BUILD"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
bash experiments/v7_front.sh
bash experiments/v7_native.sh
python -B -m splatgain.v7_service \
    --input "$SEQUENCE" --output "$OUTPUT" --build-root "$BUILD" \
    --weights "$WEIGHTS" \
    --sha256 477af9549e27dd6def3c3984d41c8422d8bb5419af5c938da9364b4912029dd2 \
    --threads 12 --policy protected
```

- `protected` 使用前端匹配和临界覆盖否决。额外的图像到地图配准通道置空。完整研究版对照另有重算匹配及图像证据。
- `links` 使用原生匹配、全部写入射线及完整边界预算。
- `light` 缩小候选和单点估值的采样预算。
- 输出包括 `field.sgx`、`result.json`、初图和跟踪输入。后两者可能含可还原的传感器信息，按数据原许可及隐私要求保管。一次调用的内部时间从装入权重后开始，不能当作[四序列冷启动批处理](V7.md)的复现。程序不会自动上传、删除或定时停止。

## 读回

```bash
python -B - "$OUTPUT/field.sgx" <<'PY'
import sys
from pathlib import Path
from splatgain.v5_wire import decode
g = decode(Path(sys.argv[1]).read_bytes())
print(g.shape)
PY
```

每行依次为世界位置 xyz、单位四元数 wxyz、三轴标准差、不透明度和 RGB。解码时检查文件摘要与合法尺度。独立程序对 fr1/desk 的 72 个写入做了三份实测交付，14 个查询角的 10 cm 正确率分别为 protected 86.083%、links 86.123%、light 86.073%。验证时移除旧试验根的环境变量，额外评估代码只用于封图后的核验。

## 多段复用推理进程

[发布的 11 号模型](https://github.com/kaiwen123-yang/SplatGain/releases/tag/iros-v7-20261229) · [新入口](../src/splatgain/v7_stream.py) · [写入验算](../experiments/v7_stream_test.py) · [公开表复核](../experiments/v7_meter_check.py)

适用对象是已同步、已配准的 Freiburg 1 格式 RGB-D 录制。这个入口从原始录制估计相机，构造初图，再调用第二批的 protected 更新。每段单独从空图开始。一次传入多段仅复用运行环境和权重。这个入口没有把研究中的后处理、真实物体上的新模型或跨段闭环放进计时。

### 运行环境

Linux 小端主机和支持 BF16 的 NVIDIA 显卡。实测环境为 Python 3.12.3、PyTorch 2.8.0+cu128、CUDA 12.8、gsplat 1.5.3、NumPy 2.3.2、SciPy 1.16.3、opencv-python-headless 4.12.0.88 和 ninja 1.13.2。C++17、OpenMP、pkg-config、OpenCV 4.5.4、libpng 1.6.37、OpenSSL 3.0.2 开发文件及 nvcc 可用。gsplat 需有可用的 CUDA 扩展或相应编译工具。运行期也可能编译边际贡献的 CUDA 库，重用时会检查源码和架构标识。

在仓库根执行。预先把发布的 NPZ 存到工作目录之外，设置环境变量 `WEIGHTS` 指向文件，`DESK`、`ROOM` 指向两段解包后的录制根目录。每段根目录应有 rgb.txt、depth.txt 和相应图像。输入 640×480，内参 525、525、319.5、239.5，深度单位为 1/5000 米。其他传感器或标定需另行适配，不可简单改名复用。

```bash
set -euo pipefail
umask 077
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
SG_RUN="$(mktemp -d -p "${WORKSPACE:?set a writable data directory}" v7.XXXXXXXX)"
export SG_RUN
export TMPDIR="$SG_RUN/tmp"
mkdir -p "$TMPDIR"
sha=477af9549e27dd6def3c3984d41c8422d8bb5419af5c938da9364b4912029dd2
printf '%s  %s\n' "$sha" "$WEIGHTS" | sha256sum -c -
bash experiments/v7_stream_build.sh
python -B -m splatgain.v7_stream --input "$DESK" "$ROOM" \
    --build-root "$SG_RUN" --output "$SG_RUN/serial" --threads 20 \
    --weights "$WEIGHTS" --sha256 "$sha" --policy protected
```

批处理吞吐测试可另给一个全新的输出目录，加 `--pipeline` 重叠下一段的跟踪和初图准备。独立冷启动只给一段，每次重启进程并新建输出。模型载入可以和第一段跟踪重叠。比较 160×120 的后端时用 `--mapping-width 160 --no-links`。相机跟踪仍看 640×480，低分辨率仍生成原始数据缓存。需要 7 至 1,024 个成功写入位姿。该程序处理一段录制后才交付地图，不据此宣称在线逐帧建图。

### 验收

- 只有输出目录有 session.json 且进程正常退出才可作为整批完成。每个编号目录的 result.json 记录计划数、成功写入、相机、传感器、模型、初图、注册记录和 field.sgx 身份。检查 scheduled 和 writes 相等。不能把丢帧算作加速。
- 跟踪记录与图像缓存含可还原的场景与轨迹，按原数据权限保留。地图用 [SGX 解码](../src/splatgain/v5_wire.py) 回读。结果的 20 字节记录仅表示磁盘点格式，内存运行开销另测。
- 原有编译路径保持不变。新路径用 SG_COARSE 输出打包的 RGB-D 流，按帧核对字节。相机、观测、关联和源图像相同也可能得到少量不同的初图点参数，不能以文件名认定地图相同。
- 仓库中的公开功能表可用 `python -B -m experiments.v7_meter_check` 独立复算。大规模实验依赖已登记的服务器输入，公开推理无需这些目录。正式时钟包含整棵子进程从启动到退出的时间。展示时分开整批和单段，外部原程序保留原来的图像接口与写盘开销，另列内层时间。
