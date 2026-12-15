# B2 开发、重放与验收

从仓库根目录用 **Linux 或 WSL 的 Bash** 执行。先按目的选择最短路径。已有数据时无需重新下载，已有权重时无需训练。B1 默认策略保持原样。

| 目的 | 所需材料 | 入口 |
|---|---|---|
| 只核实已发布数字 | 公开仓库、Python 和 NumPy | 第 1 节 |
| 跑一次真实建图，不读取查询帧 | 序列清单、建图帧、CPU 渲染器 | 第 2 节 |
| 从空克隆准备实采数据 | 数据入口与使用权限 | 第 3 节 |
| 比较写入因果差异与终态 | 固定快照、留出参考、CUDA | 第 4 节 |
| 重新生成标签或拟合网络 | 两段 B1 快照、单删记录、CUDA、拟合时另需 PyTorch | 第 5 节 |
| 测量在线开销 | 本地 Linux 文件系统、映射输入、冻结权重、CPU | 第 6 节 |

## 1. 环境与离线回归

Python 3.10 及以上。B1 参考环境见[真实平台说明](REAL.md)。建图需要 g++ 和 C++17，流式输入另需 libpng 的开发头文件和链接库（Ubuntu 包 libpng-dev）。离线双删和质量脚本使用 CUDA 前向，需要可访问的 GPU、驱动和 nvcc。训练脚本可以使用 CPU 版 PyTorch，部署使用 NumPy 权重。各阶段依赖不同。

~~~bash
# 新环境可在已激活的虚拟环境中安装。已有匹配环境时可跳过。
python3 -m pip install -e '.[real]'
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p work/b2
OUT=$(mktemp -d "$PWD/work/b2/check.XXXXXXXX")
echo "$OUT"
python3 -m unittest discover -s tests -p 'test_b2*.py' -v
python3 -B experiments/b2_influence.py --output "$OUT/influence.json"
python3 experiments/b2_viewer.py --output "$OUT/B2.html"
~~~

后续命令沿用同一个终端的 OUT。重新实验时重新创建目录；已生成目录、模型、结果和原始素材均保留。上述测试直接检查[原始计时回执与终态](../tests/test_b2_receipts.py)、[交互边际分解](../tests/test_b2_influence.py)、候选排序与数值性质。[结果汇总器](../experiments/b2_report.py) 的直接运行会重写仓库内两份 CSV。只需查看时读取 [quality.csv](../results/b2/quality.csv) 和 [resources.csv](../results/b2/resources.csv)，无需重写。

## 2. 已有工作区的建图入口

| 标识 | 输入根目录 | map / query | 使用哪段训练的模型 |
|---|---|---:|---|
| bonn | work/real/bonn | 24 / 8 | vista |
| vista | work/real/vista | 36 / 12 | bonn |
| vista_new | work/b2/extra/vista_new | 18 / 6 | bonn，冻结后不再拟合 |

目录内的 sequence.json 决定帧序和角色。tx02 是第一阶段冻结的逐事件快照，供离线反事实重放。独立建图从空图出发，不需要 tx02、查询图像或 work/b2/labels。下面用同一输入跑原版、简单补充和门控交互。只想测试一个策略时改循环列表即可。

~~~bash
for mode in b1 top36_fill route_interaction_fill; do
  python3 experiments/b2_map.py work/real/bonn/sequence.json \
    --trained-on vista --variant "$mode" --out "$OUT/map_$mode"
done
~~~

输出为 run.json 与 final.npz，含各步实际选择的峰编号、模型是否启用、终态高斯和优化器动量。加 --stream 切换到非隔行 PNG 逐行读取与 NPY 内存映射。--trained-on 指**模型来源**，非学习规则忽略该参数。训练目标必须来自其他场景。单次命令的读帧计时只作排障，正式计时见第 6 节。

## 3. 从空克隆恢复数据和快照

若本地已有表中清单和 tx02，跳过这一节。新克隆按[两段原始数据协议](REAL_PROTOCOL.md)及 [Bonn](BONN_INPUT.md)、[VisTa3D](VISTA_INPUT.md) 的数据许可与版本准备。仅下面带 --download 或 --fetch 的命令联网。Bonn 扫描需要较大空间。新增物体的质检读取参考通道核单位，但只有查询分区向评价器暴露参考值。

~~~bash
python3 -m splatgain.real.bonn work/real/bonn/raw/rgbd_bonn_static_close_far \
  work/real/bonn/raw/rgbd_bonn_groundtruth_1mm_section.zip work/real/bonn --fetch --audit
python3 -m splatgain.real.vista --download --audit
python3 experiments/b2_extra_scene.py --download
~~~

以下只在目标目录不存在时执行。两段开发片段的评分和单点删除记录已随仓库保存在 results/real_v1。使用默认配置捕获 tx02 即可，不要更换配额或步长后仍套用原来标签。新增片段的报告须本地生成。

~~~bash
for d in work/real/bonn work/real/vista; do
  python3 -m splatgain.real capture "$d/sequence.json" "$d/tx02"
done
d=work/b2/extra/vista_new
python3 -m splatgain.real run "$d/sequence.json" "$d/tx02" --device cuda \
  --output "$d/report02.json" --details "$d/views02"
python3 -m splatgain.real.verify "$d/report02.json" --details "$d/views02"
SPLATGAIN_CHECK_STREAM_ARCHIVES=1 python3 -m unittest discover -s tests -p test_stream_png.py -v
~~~

若发现旧地图、输入指纹、候选、渲染器数值或清单漂移，暂停跨版本拼接。优先对齐版本和数据，保留失败记录。不能只改哈希绕过检查。原始文件、缓存和含图像的页面留在本地。

## 4. 质量实验

使用仓库内 results/b2/models 的冻结权重。下面复现不同阶段的独立输出，均会从空图建图、评分终态，再从同一旧图冻结动作对照。后一个流程的查询结果不进入前一个流程。

~~~bash
python3 experiments/b2_evaluate.py --output "$OUT/quality.json"
python3 experiments/b2_evaluate.py --output "$OUT/extension.json" \
  --variants tiled_b1 top36_fill physical_fill unary_fill interaction_fill
python3 experiments/b2_evaluate.py --output "$OUT/route.json" \
  --variants route_unary_fill route_interaction_fill
python3 experiments/b2_evaluate.py --root work/b2/extra --scenes vista_new \
  --variants b1 tiled_b1 top36_fill physical_fill interaction_fill route_unary_fill route_interaction_fill \
  --output "$OUT/holdout.json"
~~~

只调试时可限定 --scenes bonn --variants b1 unary interaction。每个方法的 end 是与 B1 最终地图在相同留出射线上的对比，分 5 cm 和 10 cm。frozen 是 10 cm 下各自对同一无可选写入分支的差。打开与关闭边际更新的差异应在同一事件内相减。单步差不能直接累加为终态增益。检查 committed 里的 used_model 或实际保留集合，不能把回退收益归给网络。兴趣区域无有效参考时记 NA。

## 5. 标签、模型与修改位置

共享工作区若已有 work/b2/labels/bonn 和 work/b2/labels/vista，可令 LABELS=work/b2/labels 并跳过生成。新克隆或新实验使用独立目录。取 B1 的单删记录，运行有限双删和 12 点组合检验，不训练新增房间。

~~~bash
LABELS="$OUT/labels"
for scene in bonn vista; do
  python3 experiments/b2_labels.py "$scene" --out "$LABELS"
done
python3 experiments/b2_summary.py --root "$LABELS" --output "$OUT/finite_pairs.json"
python3 experiments/b2_interactions.py --output "$OUT/interaction_audit.json"
python3 experiments/b2_prediction_check.py --labels "$LABELS" --output "$OUT/prediction_check.json"
~~~

仅重训时安装 PyTorch。原训练使用 2.8.0 CPU、种子 2207、每段 160 步。每个模型只拟合一个片段，另一片段只用于验证。重新拟合时请传 --out，避免与已发布模型混淆。

~~~bash
python3 -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python3 experiments/b2_fit.py --labels "$LABELS" --out "$OUT/models"
python3 experiments/b2_evaluate.py --models "$OUT/models" --output "$OUT/refit_quality.json"
~~~

| 研究问题 | 修改入口 | 至少比较 |
|---|---|---|
| 如何定义邻接、遮挡和深度方向 | [features.py](../src/splatgain/b2/features.py) | 近对、远对和未参与训练的集合。改边后须重建配对标签 |
| 交互消息能否改善选择 | [network.py](../src/splatgain/b2/network.py) | 同权重 unary 与 interaction，再比较 MLP 和普通注意力 |
| 如何使用剩余名额 | [reallocate.py](../src/splatgain/b2/reallocate.py) 和 [policy.py](../src/splatgain/b2/policy.py) | 原排序补充、纯几何、交互及回退。新实验另存，不覆盖既有权重 |
| 如何衡量时间和内存 | [b2_timing.py](../experiments/b2_timing.py) | 原始 B1 和双方相同加速的 B1，均核对终态哈希 |

## 6. 在线预算审计

从仓库根目录调用 [b2_stage.py](../experiments/b2_stage.py)，在 WSL 的 Linux 本地文件系统上新建独立目录；勿把临时目录放到 Windows 挂载盘。脚本只复制在线源代码、模型目录、各场景清单与 map 帧对应的彩色和原始深度，按 SHA-256 核对。清单保留查询 ID 和相机元数据，但不复制查询图像、参考深度、单删双删标签或地图快照。模型目录自带汇总审计记录，策略只读对应权重。默认使用已发布权重，若测试新模型，须把相同的权重交给计时器和质量脚本，另保留模型哈希。

~~~bash
STAGE=$(mktemp -d /tmp/splatgain-b2.XXXXXXXX)
python3 experiments/b2_stage.py "$STAGE/data"
(
  cd "$STAGE/data"
  export PYTHONPATH=src
  python3 -c 'from splatgain.real.render import Renderer; Renderer("cpu")'
  python3 -c 'from splatgain.b2.png import compile_decoder; compile_decoder()'
  for variant in top36_fill route_interaction_fill; do
    python3 experiments/b2_timing.py --baseline b1 --variant "$variant" --stream B \
      --pairs 6 --scenes bonn vista vista_new --output "$OUT/${variant}_original.json"
    python3 experiments/b2_timing.py --baseline tiled_b1 --variant "$variant" --stream both \
      --pairs 6 --scenes bonn vista vista_new --output "$OUT/${variant}_shared.json"
  done
)
~~~

首轮只比较 36 点决策时，用 --variant interaction --stream none，分别选 --baseline b1 与 --baseline fast_b1，场景仅 bonn 和 vista。若没有新增房间，将上面两条命令的 vista_new 一同移除。每次审计串行运行，避免并行占用干扰时延。编译在计时前完成。

原版对照包含逐行解码、光栅化与候选算法的联合收益。共享底座对照把解码、光栅与图块搜索也给予 B1，才适合判断新增决策的额外负担。每场景 6 对 AB/BA，独立进程。总墙钟、CPU 核秒、输入加更新 P95、峰值 RSS 均需检查。逐帧时延不含输入哈希，进程总时间含导入、模型载入、输入哈希、最终地图摘要和退出。计时不含位姿前端、离线评分、教师标签和训练。用每个 worker 的 final_sha256 对照该策略质量结果里的 final，另核对输入和帧序。不得把同点数、单次跑得快或相同硬件等同于资源验收。
