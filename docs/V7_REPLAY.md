# SplatGain v7 独立推理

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
