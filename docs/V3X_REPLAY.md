# 从 RGB-D 到一张可再读的紧凑高斯图

[应用入口](../src/splatgain/v3x_map.py) · [独立读图](../src/splatgain/v3x_view.py) · [格式与校验](../src/splatgain/v3x_compact.py) · [研究队列](../experiments/v3y_queue.sh) · [唯一规划](IROS_SYSTEM.md)

## 单独使用建图和读图命令

此入口面向已经有相机估计的 RGB-D 数据。一次读取写图时刻，初始化相机与历史来源，求解相机和新旧面，聚合旧面改量，估计投影覆盖及自由空间冲突，再用写图传感器进行颜色重估，最后落盘。相机轨迹生成、闭环和重定位不属于本命令。全段覆盖和颜色修订都可能使用后来的写帧。不要将批处理标为纯在线。

D57 运行环境为 Python 3.12.3、PyTorch 2.8.0+cu128、gsplat 1.5.3、OpenCV 4.12、NumPy 2.3.2、SciPy 1.16.3。独立建图需要可用的 CUDA 与兼容的 gsplat 扩展。读取或检查 SG16 二进制只需 NumPy，渲染还要 CUDA 和 gsplat。历史实验还用到了 LPIPS 及其本地 SqueezeNet 权重、LZ4、Pillow、FFmpeg、psutil、tmux 和 flock。报告版本对应这台机器，未在新系统上完成全新安装验证。

输入遵循 [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) 的 640×480 PNG、rgb.txt、depth.txt，深度单位 1/5000 m。按小于 20 ms 的最近一对一规则配对。轨迹 CSV 至少有 index、rgb_time、depth_time、T_wc 四列。顺序和时戳必须与配对一致，使用零起始编号，排除 39、79 等留出时刻。T_wc 是 JSON 4×4 相机到世界的米制刚体矩阵，可空表示失跟。地图每八个配对取一个成功时刻，单次写入分辨率 160×120。底层 loader 有固定标定，换传感器须重新核对内参、单位和配对。

在仓库根目录、激活依赖环境后，令 INPUT 指向一条序列，TRACK 指向估计相机 CSV，OUTPUT 为新的输出目录。两条命令均拒绝覆盖已有输出。第一条无需历史权重。可将训练完成的 v3w 注意力权重作为 --weights 参数。v3v 与 v3y 的架构不同，不能互换。

~~~bash
export PYTHONPATH="$PWD/src:$PWD:${PYTHONPATH:-}"
mkdir -p "$OUTPUT"
python -Bu -m splatgain.v3x_map --input "$INPUT" --track "$TRACK" \
    --output "$OUTPUT/map.sg16" --stride 3 --updates 3
python -B - <<'PY'
import csv, json, os
from pathlib import Path
import numpy as np
p = Path(os.environ["OUTPUT"])
with Path(os.environ["TRACK"]).open() as f:
    rows = csv.DictReader(f)
    start = next(r for r in rows if int(r["index"]) % 8 == 0 and r["T_wc"])
np.save(p/"K.npy", [[525.,0.,319.5],[0.,525.,239.5],[0.,0.,1.]])
np.save(p/"T.npy", np.asarray(json.loads(start["T_wc"]),dtype=float))
PY
python -Bu -m splatgain.v3x_view "$OUTPUT/map.sg16" "$OUTPUT/view.npz" \
    --camera "$OUTPUT/T.npy" --intrinsics "$OUTPUT/K.npy"
~~~

环境变量 INPUT、TRACK、OUTPUT 应先 export。这个视点只为检查读图，不能作为留出质量。输出 NPZ 含 uint8 RGB、米制 depth_m、透明度补数 alpha、原 T_wc 和原内参 K。alpha 不低于 0.5 才读出期望深度，未命中为零。高斯字段的 SHA-256 校验尾和字节长度可在无相机时验证。文件没有存神经网络、相机、来源索引和优化器状态，不能只靠它做可回滚续训。交付字节与实际系统峰值内存要分别结算。

## 已备好历史材料的研究重放

使用独立运行根 BASE，代码放在其 repo 子目录，数据放在同级的 run、smooth 等目录。只在专用的研究副本运行，以免覆盖已有 CSV 结果。通过 [环境模板](../experiments/v3y_environment.sh) 设置同级的历史版本根，可用同名变量逐项替换。模板不含系统绝对路径、令牌、私有地址或自动下载。运行环境已有预编译加载器时可设置 RENDER，其余环境使用[通用入口](../experiments/v3x_runtime.py)。

- 历史输入与轨迹来自 [v3v 输入检查](../experiments/v3v_preflight.sh)及[相机修订](V3V_GRAPH.md)。原图、相机、训练输入和独立基线需要授权工作区已有材料。check 检验 14 个相机表及配套目录，不等同于验证全部传感器字节。各实际运行阶段继续核对指纹。
- develop 依次完成解析场、光学控制、颜色、SG16、v3w 与 v3y 训练、匹配对照和受控因子试验。feedback 只从已备好的强对照进入反馈训练及终图评价。controlled 重放受控机制。field 需要已核验的三圈私有来源及 v3v 完整和限额场。timing 需要独立构建且校验通过的 GOFusion 可执行文件和输入。all 顺序串联上述步骤。
- 训练与回放按子脚本并行，计时在主队列中串行。监控以正常退出、校验和任务回执为准。没有后台截止时间。若出现错误，先看 BASE/log/replay_阶段.log 和各子任务日志，然后核实输入、权重摘要、输出是否封存，再重启相应阶段。时钟重复必须换新的 SG_TRIAL 名称，不能覆盖已报告两批。队列不代管发布或删除。不要并发启动写入同一实验根的重复阶段。

~~~bash
source experiments/v3y_environment.sh
bash experiments/v3y_queue.sh check
tmux new-session -d -s sg-replay -c "$PWD" \
    'bash -ec "source experiments/v3y_environment.sh && bash experiments/v3y_queue.sh develop"'
~~~

tmux 新窗口需要能找到已安装的 Python 依赖。若使用已有专门的环境文件，应在窗口命令内先 source 该文件，再读取模板。执行过程中可以断开终端，结果以分阶段状态和日志为准。重放不需要聊天程序轮询。

## D57 执行核对

- 解析和注意力两个独立命令都用 fr1/desk 的 72 个写入时刻输出了 114,484 个高斯和 1,831,816 字节的可重读文件。以第一个已定位写时刻调用独立读图，均得到 640×480 的 RGB、深度、不透明度和原相机数组。
- [逐像素检查](../experiments/v3y_view_check.py)另取四段的直接、v3w 与 v3y 种子 11 共 12 张图。独立读取器的 243 次读出、74,649,600 像素与原生评分读取器的 RGB8 和浮点深度全部相同。[逐图记录](../results/v3y/reader.csv)。
- 环境入口与脚本语法核验通过。已有实验根的 check 读取 14 份配套轨迹并对齐摘要。组成各项的训练和评测脚本分别实际执行过。没有在清空后的全新机器上重建完整历史输入链。

## 本轮的单次 tmux 接续

[队列脚本](../experiments/iros_queue.sh)从已配置的实验根目录运行。默认 check 只读仓库中的结果行数，没有暗中启动后续任务。在 D57 配套环境从实验仓库根目录执行下面两句。它要求事先准备好的 Python 环境、渲染器、数据和受控的依赖路径。用于审计的只读命令与下面的重放命令分开。

~~~bash
source experiments/v3y_environment.sh
bash experiments/iros_queue.sh check
~~~

若已获准进行完整重放，可在准备好的独立实验根中执行以下命令。例子复现解析光学链。路径中的环境脚本需要先由所在设备的实际工程配置提供，脚本不保存个人路径或凭据。

~~~bash
tmux new-session -d -s sg-optical -c "$PWD" \
    'source experiments/v3y_environment.sh && bash experiments/iros_queue.sh optical'
~~~

| 入口 | 由前一步的成功决定下一步 |
|---|---|
| learn | 核对原始与修订轨，控制干预，短窗拟合，整图，约束，持续旧图拟合，再并行完整图和等前缀，最后计算可选上限 |
| field | 需要私有三折材料，初次位姿、固定读图、增密和完全相同评分 |
| raw | 需要原生建图器、独立外部程序和 TUM 传感器目录。先跑三组稀疏定位，再核对额外帧，最后两组更密定位和汇总 |
| additional | 依赖已验证的独立外部程序、原生二进制、既有模型和标定。接收官方五序列组件后，分别建图与评价 |
| history | 依赖已有的第二批原生场。检查可见空域、修改不透明度并重读，随后做等量干预 |
| optical | 构建并检验数值核，四条序列先封存再读图，输出解析控制 |
| clock | 需已通过原生保真、配置 NVML Python 接口和外部系统。只允许在无已计时目录的独立环境重放两批计时 |

设置各分支已支持的环境并行上限，适配设备的剩余显存。五路拟合使用多个进程，整图与固定前缀可以同时处理。计时单独执行。队列不会自行上传、删除文件或常驻调度，也没有训练时长截止条件。按路线在实验根的 log 下写出阶段日志、退出码和总体退出码。退出码非零时保留全部失败，查对应程序和输入后再决定是否重放。部分底层命令会覆盖同名分析表，避免把复核目录用作新跑的目录。

本次只对总入口运行语法和 check。底层工作按批次在独立 tmux 中实际跑过，没有用总入口在全新空机上再次训练。既有二进制、依赖数据和权重不随 Git 自动获得。
