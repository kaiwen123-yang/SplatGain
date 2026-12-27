# 用一个公开权重复跑原生 RGB-D 建图

[推理文件](https://github.com/kaiwen123-yang/SplatGain/releases/tag/iros-native-20261227) · [头部和身份检查](../experiments/sgnet_check.py) · [编译与示例](../experiments/native_example.sh) · [权重导出](../experiments/v3aw_weights.py) · [计时范围](V3AW_NATIVE.md)

这些文件只包含本项目从头拟合的线性层、归一化、偏置和模型标识。两个架构都使用同一批三段 TUM 训练来源，种子 11。同系列的其他种子、优化器、训练中间状态、地图、轨迹和传感器未打入文件。P1 走廊、ETH3D 与四段 fr1 未用作这批权重的拟合数据。权重可复现指定输入下的推理条件，不保证重新训练或者在不同 GPU 上作离散决策时逐位相同。

## 最小例子

已具备 CUDA 开发工具链的 Linux 系统需要 g++、OpenMP、OpenCV 4、pkg-config、libpng、OpenSSL 的 libcrypto、CUDA 的 nvcc、cuBLAS、cuSOLVER，以及 Python 3 与支持 BF16 的 NVIDIA GPU。例子按实际 GPU 的 compute capability 选择目标。多卡或交叉编译时可显式指定 SG_ARCH。代码支持已注册的 TUM 格式，本次示例只验证相应的传感器文件。真实 RGB-D 设备需要另行适配内参与时钟。

1. 获取此标签对应的源码。准备一段 [TUM RGB-D Benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) 的 freiburg1 序列，遵守数据集说明。序列目录下应有 rgb.txt、depth.txt 及它们列出的图像。不需要动捕文件。示例选 freiburg1_desk。
2. 在[发布页](https://github.com/kaiwen123-yang/SplatGain/releases/tag/iros-native-20261227)只取所需的 `au_joint_11.sgnet`，放在本地自选的权重目录。无需下载其余九个文件。在使用 AutoDL 时优先检查官方学术加速的状态。此前入口已提示停止维护，下载与复核可在授权的本地环境完成。
3. 在仓库根运行下面的命令。环境变量分别指向序列目录、权重目录和一个尚不存在的输出目录。示例默认使用 12 个 CPU 线程。输出包含输入的低分辨率等距取样，按原数据的访问约定保管。

```bash
python3 -B experiments/sgnet_check.py "$WEIGHTS/au_joint_11.sgnet"
bash experiments/native_example.sh "$SEQUENCE" "$WEIGHTS/au_joint_11.sgnet" "$OUTPUT"
```

编译后从 RGB-D 配对开始，按每四个位置估计一次、每八个位置写图，显式排除留出查询。默认前端不额外调整像素。建图默认 stride 为 4，采用设备内稀疏求解与完整六层、六次可见性和后续调色。两个进程在示例中串行运行。编译、单次重放和文件核对不能充当交替计时结果。输出目录中有两个程序、tracking.json、mapping.json、input/ 与 result/。验证程序读取 SG16 地图、相机文件、模型和来源相机身份，核对点数、帧数和摘要。au 架构需要至少七个有效写入，当前完整单段最多 256 个。检查程序自身只用 Python 标准库。

## 只下载实际需要的程序参数

| 文件组成 | 作用 | 每份字节 |
|---|---|---:|
| ah_joint_11、ah_plain_11、ah_pool_11、ah_external_11 | 29 个消息通道，联合、仅静态、池化、外置 |85,384,872|
| au_joint_11、au_plain_11、au_pool_11、au_external_11 | 66 个消息通道，完整及三个结构对照 |85,441,704|
| au_pose_11、au_ray_11 | 同一光学组的保留相机或射线反馈的消融 |85,441,704|

每个名字均加 `.sgnet` 后缀。文件独立使用。所有摘要分别见[相机版本](../results/v3aw/ah_weights_11.csv)和[射线版本](../results/v3aw/au_weights_11.csv)。无参数执行 `python3 -B experiments/sgnet_check.py` 可列出十个文件的预期摘要。不要把它们交给通用 Python 反序列化程序。原生读取器按固定顺序和固定字节数加载。不含执行代码。较新的交替预测与接触精度试验使用其他输入层及求解过程，不能与这些文件直接互换。

## 下载重放的核对

[原生权重发布](https://github.com/kaiwen123-yang/SplatGain/releases/tag/iros-native-20261227)固定在 [8c9512c](https://github.com/kaiwen123-yang/SplatGain/tree/8c9512c5d698b46a518b026ef8ef239dc99955d4)。十个文件共 854,189,712 字节，上传前、草稿和正式公开状态分别完整核对。只需要主组时可直接取 [au_joint_11.sgnet](https://github.com/kaiwen123-yang/SplatGain/releases/download/iros-native-20261227/au_joint_11.sgnet)，核对 SHA-256 为 `b01dde4fe43b7e2749e96d7d13a4502d4008499f9cf507679f6ea9d4d1cba75b`。

D57 以原权重和公开下载版本各自在新目录编译，再从同一个 fr1/desk 开始。两次都是 72/72 次有效写入、71,999 个高斯。输入和硬动作摘要一致。输出相机矩阵元素的最大差为 0.0000000298。一处中心量化后相差 0.0711 mm，19 处峰值和 31 处颜色有差别。两份地图均通过各自的文件完整性与输入核对，地图摘要并不相同。

[两份实际终图的留出复核](../results/v3aw/release/replay.csv)覆盖每份 14 个视角、3,208,480 个有效测量。10 cm 命中分别 86.419956% 和 86.420081%，第二次相对第一次恢复六个、损失两个。独立建图的浮点累加与量化不应按文件逐位相同验收。两份已保存终图各自复读两次，数值表逐字节重现。[重放验证程序](../experiments/native_example_check.py)依赖研究环境的评测渲染器，单独建图例子不需要安装该渲染器。
