# 从公开的 RGB-D 录像重建并读取方向颜色

[工作站八轮结果](V8.md)第 106 节 · [模型](https://github.com/kaiwen123-yang/SplatGain/releases/tag/iros-v8-protected-20261231) · [三份实际重建](../results/v8/color_public.csv) · [另 14 个时刻的测量](../results/v8/color_public_score.csv) · [离线核对](../experiments/v8_color_public_check.py)

## 先选正确的版本

从公开的 odds 11 权重出发。新命令在完整保护、初次着色与神经地图更新之后，再以同一份写入流拟合随视角改变的颜色。末端没有额外训练参数。第 106 节的主版本是每色通道单独使用三维斜率的 vector。另有共用一组斜率的 luma、只追加常数校正的 flat。读图程序仍支持[未经这一步追加处理的版本](V8_PROTECTED.md)。新编码要求方向文件头，不能用早期的二层读取器静默丢弃最后几项。

输入为 [TUM RGB-D fr1/desk](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download) 的已解压数据。彩色与深度以原标定配准，原图 640×480，焦距 525，主点 (319.5,239.5)，深度码除以 5,000 得到米。命令只适用于此处的相机、单位、帧选择和时间配对约定。第一轮计时不含编译、预下载和评分。外部对照独立执行，不是这一命令的依赖。

## 复跑

在 Linux 源码检出根使用新的工作目录。参考环境为 CUDA 12.8、PyTorch 2.8.0+cu128、gsplat 1.5.3、NumPy 2.3.2、SciPy 1.16.3、Python 3.12 与能做 BF16 推理的 NVIDIA 工作站。还需要 Pillow、OpenCV、g++、nvcc、pkg-config、OpenMP、libpng 和 OpenSSL 开发库。新根只放本次构建和输出。以下下载方式用 GitHub CLI，也可从上面的预发布单独下载同名文件并核对摘要。

```bash
set -euo pipefail
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export SG_RUN="$PWD/work/direction-demo"
export RGBD="$PWD/data/rgbd_dataset_freiburg1_desk"
export SHA=8f0fc69aa22a1fc9f16d6657b20a80f94afdb801851771a9fce758d0ec2953df
export MODEL="$SG_RUN/SplatGain-v8-odds11.npz"
mkdir -p "$SG_RUN"
gh release download iros-v8-protected-20261231 --repo kaiwen123-yang/SplatGain \
  --pattern SplatGain-v8-odds11.npz --dir "$SG_RUN"
python -B -m experiments.v8_protected_release --check "$MODEL"
bash experiments/v8_native_build.sh
arch=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader --id=0 | tr -d '.')
nvcc -arch="sm_$arch" -std=c++17 -O3 -Xcompiler -fPIC -shared \
  src/splatgain/native/v8_direction.cu -o "$SG_RUN/direction.so"
module_sha=$(sha256sum "$SG_RUN/direction.so" | cut -d' ' -f1)
python -B -m splatgain.v8_color_process \
  --input "$RGBD" --destination "$SG_RUN/vector" \
  --native "$SG_RUN/compact_native" --weights "$MODEL" --sha256 "$SHA" \
  --direction "$SG_RUN/direction.so" --module-sha256 "$module_sha" --channels 3 --batch 2
python -B -m splatgain.v8_read --field "$SG_RUN/vector/0000/field.bin" \
  --cameras "$SG_RUN/vector/0000/tracker/mav0/gt_trajectory.csv" \
  --index 0 --out "$SG_RUN/vector-view"
```

换成 `--channels 1` 或 `--channels 0` 时同时换一个未使用的目标目录。已有同版本构建和下载无需重复。系统按步幅 4 跟踪、8 写入，建图只使用固定的 160×120 测量网格。相机表文件名是沿用的接口，该轨迹来自前端估计。最后一条命令不加载权重或原始图像，输出 rgb.png 和单位为米的 depth_m.npy。它使用一个写入位置自检。正式评分用的另 14 个时刻未参与建图。

## 这次实际重建

| 编码 | 通道参数 | 文件字节 | 10 cm 命中 | 2 cm 命中 | PSNR dB | SSIM | LPIPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| flat |0|1,788,597|2,762,563|1,592,979|13.4620|.49923|.47404|
| luma |1|2,056,857|2,762,563|1,592,980|13.5064|.50131|.47268|
| vector |3|2,593,377|2,762,563|1,592,979|13.5114|.50166|.47170|

三份文件均为 72 次写入、89,420 颗高斯。独立读取首帧 306,931 个有覆盖像素，和实验读取器比较，RGB 字节与深度完全一致。另 14 个时刻的有效分母为 3,208,480。三条完整进程各自重建，因数值归约和量化，2 cm 命中有一次相差 1。第 100 节的固定几何对照直接读取同一张旧图，不能混用这两个结论。速度看[所有进程实测](../results/v8/color_pairs.csv)。未在目标板上运行。

## 来源

数据由 J. Sturm、N. Engelhard、F. Endres、W. Burgard 和 D. Cremers 提供，见 [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)、[IROS 2012 基准原文](https://cvg.cit.tum.de/_media/spezial/bib/sturm12iros.pdf)及 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本项目做了抽样、跟踪、训练、地图重建、颜色拟合和评测。训练仅使用另三段 TUM 的原始训练与内部诊断窗口。

## 包含几何再估和缺测颜色的完整命令

第 140 节以 160 宽有效传感器网格、方向颜色的三组斜率和椭圆支撑代价 1 工作。先完成上方编译、公开 NPZ 检查并设置相同环境。以下示例要求已经准备好四个允许使用的原始 TUM 目录，分别赋给 FR1_DESK、FR1_DESK2、FR1_XYZ、FR1_ROOM。

```bash
nvcc -arch="sm_$arch" -std=c++17 -O3 -shared -Xcompiler -fPIC \
  src/splatgain/native/v8_support.cu -o "$SG_RUN/tangent.so"
tangent_hash=$(sha256sum "$SG_RUN/tangent.so" | cut -d' ' -f1)
python -B -m splatgain.v8_color_process \
  --input "$FR1_DESK" "$FR1_DESK2" "$FR1_XYZ" "$FR1_ROOM" \
  --destination "$SG_RUN/ahead" --native "$SG_RUN/compact_native" \
  --weights "$MODEL" --sha256 "$SHA" --direction "$SG_RUN/direction.so" \
  --module-sha256 "$module_sha" --channels 3 --batch 2 --background \
  --strength 1 --support "$SG_RUN/tangent.so" --support-sha256 "$tangent_hash" --prefetch
python -B -m splatgain.v8_read --field "$SG_RUN/ahead/0000/field.bin" \
  --cameras "$SG_RUN/ahead/0000/tracker/mav0/gt_trajectory.csv" \
  --index 0 --out "$SG_RUN/first-view"
```

读取仅需要组合文件和给定相机。前缀 18,476 字节是缺测方向均色。后面是两层带方向的三维高斯，读取颜色表不改变米制深度。去掉 --prefetch 为 serial。改用 --compact 为仅稀疏编码。独立复跑更换目标目录，避免改已有结果。四段一次提交的收益依赖可提前处理下一段，单段不保证缩短。公开 NPZ 与正式计时中的模型权重相同，封装和初始化时长可不同。

## 从公开 NPZ 实际完成的整批复跑

[生成与独立首帧检查](../results/v8/prefetch_public.csv) · [四段全部 81 个评分视角](../results/v8/prefetch_replay.csv) · [只读复算](../experiments/v8_prefetch_replay_check.py)

同一个公开 NPZ 从头处理全部 418 次写入，产生 478,420 颗高斯，四份文件合计 13,948,872 字节。每份图在独立进程内只加载文件和相机，四张首帧的颜色与深度逐位匹配研究读取器。有深度覆盖的像素按四段依次为 306,821、307,200、305,599、306,851。整段另以 81 个时刻复算，段等权的 10 cm 与 2 cm 为 83.374045% 与 43.016801%，PSNR 15.179501、SSIM .550124、LPIPS .420611。对八轮时钟对应地图的段均差分别小于 .00001 和 .00003 个百分点。独立构图不要求所有位置编码逐位相同。此处不复用时间。

## v9　把两个曝光时刻放入处理流程

[原理](V9.md)第 10、16、20 节。[单条冷进程](../results/v9/shared_clip_summary.csv)。沿用上文的构建、环境变量、公开 odds 11、方向库和切平面库。只改本次调度入口，目录取一个新名称。在支持 OpenMP 的 Linux 上可以这样编译运行。

```bash
g++ -std=c++17 -O3 -ffp-contract=off -fopenmp -march=native -fno-math-errno \
  -fPIC -shared -Wall -Wextra -Werror src/splatgain/native/v9_motion.cpp \
  -o "$SG_RUN/motion.so"
motion_hash=$(sha256sum "$SG_RUN/motion.so" | cut -d' ' -f1)
python -B -m splatgain.v8_color_process \
  --input "$RGBD" --destination "$SG_RUN/profile" \
  --native "$SG_RUN/compact_native" --weights "$MODEL" --sha256 "$SHA" \
  --direction "$SG_RUN/direction.so" --module-sha256 "$module_sha" --channels 3 --batch 2 \
  --background --strength 1 --compact --support "$SG_RUN/tangent.so" \
  --support-sha256 "$tangent_hash" --motion profile --motion-threads 5 \
  --motion-module "$SG_RUN/motion.so" --motion-sha256 "$motion_hash"
python -B -m splatgain.v8_read --field "$SG_RUN/profile/0000/field.bin" \
  --cameras "$SG_RUN/profile/0000/revised/mav0/gt_trajectory.csv" \
  --index 0 --out "$SG_RUN/profile-view"
```

- `tracker` 保留原前端结果，`revised` 保存深度时刻的修正轨迹和按此采样的彩色。不向程序提供评价图像或动捕。首帧仅用于检查重读。若测试运动缺失或改变配对方式，原命令会拒绝，须保留新协议与丢帧情况。
- 去掉最后两行运动参数并换新目录，可回到 original。profile 的调度不允许额外准备下一条保护层，但如果一次给多个输入，原跟踪器与初图仍可并行。这里只给一条。整条录像在求解时可用，不能拿它作实时性证明。
- 已实测的成对进程加载 D57 的对应训练终点，上文命令示出相同参数的公开 NPZ 接口。不同库、处理器或归约次序可能造成轨迹、量化与动作差异。核对的是完整输出与输入身份，不能向其他平台承诺同一耗时。
