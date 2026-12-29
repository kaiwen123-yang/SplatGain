# 从 TUM 录制到普通高斯地图

[发布的 11 号模型](https://github.com/kaiwen123-yang/SplatGain/releases/tag/iros-v7-20261229) · [新入口](../src/splatgain/v7_stream.py) · [写入验算](../experiments/v7_stream_test.py) · [公开表复核](../experiments/v7_meter_check.py)

适用对象是已同步、已配准的 Freiburg 1 格式 RGB-D 录制。这个入口从原始录制估计相机，构造初图，再调用第二批的 protected 更新。每段单独从空图开始。一次传入多段仅复用运行环境和权重。这个入口没有把研究中的后处理、真实物体上的新模型或跨段闭环放进计时。

## 环境

Linux 小端主机和支持 BF16 的 NVIDIA 显卡。实测环境为 Python 3.12.3、PyTorch 2.8.0+cu128、CUDA 12.8、gsplat 1.5.3、NumPy 2.3.2、SciPy 1.16.3、opencv-python-headless 4.12.0.88 和 ninja 1.13.2。C++17、OpenMP、pkg-config、OpenCV 4.5.4、libpng 1.6.37、OpenSSL 3.0.2 开发文件及 nvcc 可用。gsplat 需有可用的 CUDA 扩展或相应编译工具。运行期也可能编译边际贡献的 CUDA 库，重用时会检查源码和架构标识。

在仓库根执行。预先把发布的 NPZ 存到工作目录之外，设置环境变量 `WEIGHTS` 指向文件，`DESK`、`ROOM` 指向两段解包后的录制根目录。每段根目录应有 rgb.txt、depth.txt 和相应图像。输入 640×480，内参 525、525、319.5、239.5，深度单位为 1/5000 米。其他传感器或标定需另行适配，不可简单改名复用。

```bash
set -euo pipefail
umask 077
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export SG_RUN="$(mktemp -d -p "${WORKSPACE:?set a writable data directory}" v7.XXXXXXXX)"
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

## 验收

- 只有输出目录有 session.json 且进程正常退出才可作为整批完成。每个编号目录的 result.json 记录计划数、成功写入、相机、传感器、模型、初图、注册记录和 field.sgx 身份。检查 scheduled 和 writes 相等。不能把丢帧算作加速。
- 跟踪记录与图像缓存含可还原的场景与轨迹，按原数据权限保留。地图用 [SGX 解码](../src/splatgain/v5_wire.py) 回读。结果的 20 字节记录仅表示磁盘点格式，内存运行开销另测。
- 原有编译路径保持不变。新路径用 SG_COARSE 输出打包的 RGB-D 流，按帧核对字节。相机、观测、关联和源图像相同也可能得到少量不同的初图点参数，不能以文件名认定地图相同。
- 仓库中的公开功能表可用 `python -B -m experiments.v7_meter_check` 独立复算。大规模实验依赖已登记的服务器输入，公开推理无需这些目录。正式时钟包含整棵子进程从启动到退出的时间。展示时分开整批和单段，外部原程序保留原来的图像接口与写盘开销，另列内层时间。
