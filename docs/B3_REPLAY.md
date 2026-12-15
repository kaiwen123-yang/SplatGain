# B3 共建指南 · 从 B1 快照到逐视角监督、地图质量与在线成本

[贡献定义与冻结方案](B3_THEORY.md) · [文献依据](B3_RELATED.md) · [B1 输入协议](REAL_PROTOCOL.md) · [B2 数据与成本对照](B2_REPLAY.md)

以下命令使用 Ubuntu 22.04 或 WSL 的 Bash，在仓库根目录执行。已有两套复现资产时，先核对清单和标签，通常可以跳过下载和重建。每轮另取输出目录，保留原始运行和协作者的工作。

只复核已发布的数表，可做第 1 节的环境与输出目录准备后直接跳到第 10 节。只看单段建图可在准备好第 2 节对应输入后跳到第 7 节。使用冻结权重重做四段质量与计时，执行第 1–3、6、9、10 节。核查监督和校准另看第 4、5、8 节。

## 1. 先检查本地工作区

若已有项目虚拟环境就直接激活。新环境的依赖见 [B2 环境说明](B2_REPLAY.md)。在线映射需要 NumPy、Pillow 与支持 C++17 的 g++，逐行解码需要 libpng 开发库。首次 GPU 评分需可用的 CUDA 设备和 nvcc。Bonn 数据准备还使用 OpenCV。训练与推理环境分开核对。

~~~bash
if [ -x .venv/bin/python ]; then
  source .venv/bin/activate
fi
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
git status -sb
git rev-parse --short HEAD
mkdir -p work/b3
OUT=$(mktemp -d "$PWD/work/b3/check.XXXXXXXX")
echo "$OUT"
python3 -m unittest discover -s tests -p 'test_b3*.py' -v
~~~

后续示例沿用同一终端的 OUT。以下只读检查列出已准备的片段和事件数。公共仓库包含代码及数值回执，原始帧、tx02 和逐视角监督缓存保留在各自的本地工作区。

~~~bash
python3 - <<'PY'
from pathlib import Path
import json
for root in ("work/real/bonn", "work/real/vista",
             "work/b2/extra/vista_new", "work/b3/extra/vista_b3"):
    p = Path(root)
    if not (p / "sequence.json").is_file():
        print(root, "no local sequence")
        continue
    d = json.loads((p / "sequence.json").read_text(encoding="utf8"))
    roles = [r["role"] for r in d["frames"]]
    print(d["name"], "map", roles.count("map"), "query", roles.count("query"),
          "tx02", (p / "tx02/manifest.json").is_file(),
          "reference score", (p / "report02.json").is_file())
PY
~~~

| 片段 | 目录 | 建图 / 留出 | B3 用途 |
|---|---|---:|---|
| Bonn 静态远近 | work/real/bonn | 24 / 8 | 23 个可选事件，作为一个训练来源，评价时使用桌面权重 |
| VisTa3D 桌面 | work/real/vista | 36 / 12 | 35 个可选事件，作为另一个训练来源，评价时使用 Bonn 权重 |
| VisTa3D 走廊 | work/b2/extra/vista_new | 18 / 6 | B2 已看过，作为回归片段，使用 Bonn 权重 |
| VisTa3D 厨房 | work/b3/extra/vista_b3 | 18 / 6 | B3 新物体检查，使用冻结的 Bonn 权重，不参与选参或拟合 |

## 2. 只恢复缺少的输入

前两段和走廊若已有相同版本的清单、数据和快照，无需重跑。若从空克隆开始，请先按 [B2 指南第 3 节](B2_REPLAY.md) 取得 Bonn、桌面和走廊的输入。检查 [Bonn](BONN_INPUT.md) 和 [VisTa3D](VISTA_INPUT.md) 的许可、外参与尺度。

**只有新厨房片段缺失时**，执行第一条下载命令。若已有完整下载缓存，可直接执行第二条做离线核验。脚本保留原有文件，发现同名文件内容不合预期会拒绝覆盖。

~~~bash
python3 experiments/b3_extra_scene.py --download
python3 experiments/b3_extra_scene.py
~~~

[厨房输入脚本](../experiments/b3_extra_scene.py) 固定同一 VisTa3D 发布版本的 kitchen/bike_kitchen，取前 24 个有效位姿。每四帧最后一个留作查询。核验会检查图像哈希、帧表、相机方向和深度单位。质检读到的参考通道只能用于核验，正式建图仅读取 map 记录允许的输入。查询轨迹来自作者估计，按给定位姿建图解释。

## 3. 从 sequence.json 建立 B1 事件

**仅当对应的 tx02 不存在时执行。** 默认步长为 4、最多 48 个可选动作、2 步固定优化。使用其他配额或相机顺序的旧实验不能直接套用已发布的单删或双删记录。下列命令在已有目录时会跳过写入，并检查是否存在完整清单。若有半成品，先找出中断点，勿直接删除或覆盖。

~~~bash
for d in work/real/bonn work/real/vista; do
  if [ ! -e "$d/tx02" ]; then
    python3 -m splatgain.real capture "$d/sequence.json" "$d/tx02" || break
  fi
  test -s "$d/tx02/manifest.json" && test -s "$d/tx02/final.npz" || break
done
~~~

走廊与厨房还需要本地生成的 B1 评分档案。以下保留既有快照，若只有快照而没有报告，则使用 score 重放快照。如已同时存在报告和明细，直接运行 verify 核对，不再重新生成。两个新增片段各应有 18 次事务、6 个留出视角。

~~~bash
for d in work/b2/extra/vista_new work/b3/extra/vista_b3; do
  if [ ! -e "$d/tx02" ]; then
    python3 -m splatgain.real capture "$d/sequence.json" "$d/tx02" || break
  fi
  if [ ! -e "$d/report02.json" ] && [ ! -e "$d/views02" ]; then
    python3 -m splatgain.real score "$d/sequence.json" "$d/tx02" --device cuda \
      --output "$d/report02.json" --details "$d/views02" || break
  fi
  python3 -m splatgain.real.verify "$d/report02.json" --details "$d/views02" || break
done
~~~

## 4. 生成和复核逐视角监督

B1 的单删归档与 B2 的双删归档包含按事件合并后的计数。视角大小和对应相机信息在汇总时已丢失，因此只读取原来的总分不能恢复 B3 的视角或组等权标签。若两份新标签缓存均已同步，可设 LABELS=work/b3/labels，跳过下一段重新提取。B2 的 work/b2/labels 不能替代它。

~~~bash
LABELS="$OUT/labels"
for scene in bonn vista; do
  python3 experiments/b3_extract.py "$scene" --root work/real \
    --device cuda --out "$LABELS" || break
done
~~~

[提取程序](../experiments/b3_extract.py) 默认使用 CUDA 做留出评分，允许显式指定 --device cpu。不同后端都须通过相同的 B1/B2 计数检查，不能靠放松容差使不一致的标签入库。读取的是各场景的 sequence.json、tx02、[已发布的 B1 计数](../results/real_v1) 和 [B2 真实二阶干预](../results/b2/finite_pairs.json)。每个非空事件保存一份 NPZ。已有同名场景输出目录时，程序会停止，应使用新的输出路径。

| 项目 | Bonn | VisTa3D 桌面 |
|---|---:|---:|
| 事件文件 | 23 | 35 |
| 单删干预 | 1,104 | 1,680 |
| 近邻双删干预 | 276 | 420 |
| 逐视角 4×4 计数表 | 11,040 | 25,200 |

每份文件的 single 和 double 均按「动作、视角、删点分支状态、完整分支状态」排列。四类依次为过近、正确、过远和未命中。每张表总数等于该视角有效参考数。对每个动作，沿视角相加应找回 B1 的原单删矩阵。两个单删净值之和减去双删净值，应还原对应 B2 二阶差分。上述关系只在原始计数上做回归。

以下示例只读取监督缓存，不运行渲染或训练。已有同步缓存时先执行 LABELS=work/b3/labels，然后使用同一终端继续。

~~~bash
python3 - "$LABELS" <<'PY'
from pathlib import Path
import sys
import numpy as np
from splatgain.b3.contribution import MODES, targets
for name, count, views in (("bonn", 23, 8), ("vista", 35, 12)):
    paths = sorted((Path(sys.argv[1]) / name).glob("*.npz"))
    if len(paths) != count:
        raise ValueError(f"{name}: expected {count} events, got {len(paths)}")
    for path in paths:
        with np.load(path, allow_pickle=False) as f:
            d = dict(f)
        if d["single"].shape != (48, views, 4, 4) or d["double"].shape != (12, views, 4, 4):
            raise ValueError(f"Unexpected axes in {path}")
        for mode in MODES:
            t = targets(d, mode)
            if not (np.isfinite(t["m"]).all() and np.isfinite(t["interaction"]).all()):
                raise ValueError(f"Non-finite labels in {path}, {mode}")
    print(name, len(paths), "checked")
PY
~~~

[贡献计算](../src/splatgain/b3/contribution.py) 的 raw 使用固定计数缩放，pooled 保留 B1 总有效射线分母，views 先等概率抽视角，grouped 先对相机姿态组等权，risk 额外提高过近表面代价。跨方法比较统一回到同一组留出射线和相同评价尺度。新增片段不能加入上面的训练监督集合。

## 5. 只核查标签，或重新拟合

确认 LABELS 指向含 bonn 和 vista 两个子目录的监督根目录。共享工作区优先使用以下只读分析。需要分析刚生成的新标签时，保留上一节的 LABELS 并跳过第一行。

~~~bash
LABELS=work/b3/labels
python3 experiments/b3_measure.py --root "$LABELS" --output "$OUT/measure.json"
~~~

[归一化诊断脚本](../experiments/b3_measure.py) 读取原始计数，在不训练网络的情况下检查视角复制、仅某视角像素加倍、整组重复、顺序改变、去掉一个组等操作。核对各模式的视角质量分配与候选贡献排序。相同来源 ID 的副本必须一致。不同 ID 即使位姿相同也可能改变组内均值。脚本里的选择变化只衡量一阶标签，不能当作最终地图质量。

如已拥有冻结模型，复核结果时不必训练。需要重新拟合时使用装有 PyTorch 的项目环境。原始 CPU 版依赖可按 [B2 指南第 5 节](B2_REPLAY.md) 安装。选择全新输出路径，避免误写仓库内的参考权重。

~~~bash
python3 experiments/b3_fit.py --labels "$LABELS" --out "$OUT/models"
~~~

[拟合脚本](../experiments/b3_fit.py) 按源序列与目标模式输出 JSON 权重及 audit.json。文件名前缀表示**训练来源**。每次只训练一条源序列，另一段只用于核对预测和排序。两段互换，均不加载走廊、厨房的留出标签。模型的两条输出分别描述代价变化的质量和方向。保留原峰值排序的前 24 点，在后 24 点中再保留 12 点。后续深度补充由策略单独处理。

| 诊断字段 | 应当怎样读 |
|---|---|
| matched_mae、matched_zero | 在相同目标下比较网络与全零预测，不能直接横比不同归一化目标下的绝对值 |
| matched_pair_mae、matched_pair_zero | 判断双点预测是否提供超过全零基准的信息 |
| pooled_unary_regret | 所选尾部点相对同配额最优尾部集合，在统一 pooled 单点标签上损失多少。未包含真实共同作用，也没有测后续地图演化 |
| numpy_max_abs | 部署读出与 PyTorch 对照的数值差。脚本还会检查所选编号是否相同 |

改动[分组规则和代价](../src/splatgain/b3/contribution.py)时，从原始四状态表重新计算监督即可。改动候选全集、配对视角、正确阈值或优化步数时，必须从对应分支重新计分。改动[模型与条件删除](../src/splatgain/b3/model.py)时，先保留相同标签与固定特征，再检查同权重关闭二阶项的差异。

## 6. 分开评价固定事件与连续建图

[质量评估](../experiments/b3_evaluate.py) 默认使用仓库内的 B2、B3 权重，调用 [B1 快照重放与连续评估](../experiments/b2_evaluate.py)。留出渲染固定使用 CUDA。程序检查参考查询哈希、B1 逐次地图哈希和冻结事件的补回、损害计数。保留所有默认场景与策略，才能生成第 10 节的完整对照表。

~~~bash
python3 experiments/b3_evaluate.py --work work --models results/b3/models \
  --output "$OUT/quality.json"
~~~

阅读每个场景与策略下的三个结果。

| 字段 | 比较对象 | 解释 |
|---|---|---|
| frozen、frozen_summary | 从同一 B1 快照出发，固定基础动作与候选池，相对只做基础动作的分支 | 各事件的补回、损害和净变化。可对同一事件作策略差，不能把事件之和当成最后一张地图的收益 |
| committed、end | 各策略从空地图独立运行，逐帧提交，终态对照原始 B1 | 主指标取 end → 10 → full 的 net_count 和 100 × net，分别是净正确射线数和覆盖率变化百分点。再看 5 cm、区域、近远错面、漏面、PSNR 和 SSIM |
| per_view、view_diagnostics | 同一终态与 B1 的逐视角转移 | 10 cm 下分别按 pooled、views、grouped 汇总。correct_pp 表示覆盖率变化，risk_adjusted_pp 再扣除过近比例增量的一半。后者仅作诊断 |

如只验证第 5 节重拟合模型，可另取一个输出文件。下例对比风险模型与关闭二阶项的同权重策略。该子集没有完整的场景和 B2 对照，不能作为主表输入。

~~~bash
python3 experiments/b3_evaluate.py --work work --models "$OUT/models" \
  --scenes vista_b3 --variants b1 tiled_b1 top36_fill b3_risk b3_unary \
  --output "$OUT/check_refit.json"
~~~

## 7. 在一条序列上独立建图

[单序列入口](../experiments/b3_map.py) 只读清单和建图帧，不需要监督、留出图像、tx02 或训练框架。参数 --trained-on 指定**权重来源**。Bonn 用 vista，桌面、走廊、厨房都用 bonn。以下示例在厨房运行发布版策略，使用逐行 PNG 解码。

~~~bash
python3 experiments/b3_map.py work/b3/extra/vista_b3/sequence.json \
  --trained-on bonn --variant b3_risk --models results/b3/models \
  --stream --check vista_b3 --out "$OUT/map_kitchen"
~~~

建图完成后，--check 才读取[已发布的质量记录](../results/b3/quality.json)，逐帧核对候选池大小、基础点数、保留编号、模型调用和更新后哈希，再核对最终地图。通过后输出 run.json 与 final.npz。测试新片段或新权重时省略 --check，另给空路径。run.json 的 read_update_ms 可用于排查单帧延迟，正式成本用第 9 节的独立进程对照。

## 8. 核对预测校准与联合删除误差

沿用第 4 或第 5 节设置的 LABELS。此处只需要 Bonn、桌面两组逐视角监督和仓库内的冻结记录。

~~~bash
python3 experiments/b3_calibration.py --root "$LABELS" \
  --output "$OUT/calibration.json"
~~~

[校准脚本](../experiments/b3_calibration.py) 固定读取 [B3 权重及训练审计](../results/b3/models)、[B2 事件](../results/b2/finite_pairs.json) 和 [B2 子集预测](../results/b2/prediction_check.json)。它核对候选、训练张量哈希及跨场景划分，不加载第 5 节的本地重拟合结果。各指标的定义见[校准说明](B3_CALIBRATION.md)。

- exposure、positive、negative 分别检查总变化、正向和负向质量。relative_bias 为预测总量与真值总量之比减一，relative_l1 为绝对误差和除以真值总量。分母为零时记录 null。
- difference_ce 是网络相对训练来源常量预测的交叉熵差，以自然对数计，负值表示改善。比较时保持目标模式相同。
- count_check 只在 raw、pooled 下可将预测换回正确射线数。对随机删 12 点和成簇删 12 点分别查看 mae_delta_vs_b2，负值表示误差减少。缺少子集的分视角转移时，无法把 views、grouped、risk 的预测唯一换回计数。

## 9. 在 WSL 独立测量在线成本

使用第 2 节四段输入和发布权重。先从仓库根目录用[复制脚本](../experiments/b2_stage.py)准备 Linux 文件系统中的新目录。它保留清单、建图帧、代码与模型，逐文件核验哈希，额外两段在副本中统一放到 work/real。查询图像、标签和快照不进入计时目录。OUT 必须保持第 1 节生成的绝对路径。

~~~bash
STAGE=$(mktemp -d /tmp/splatgain-b3.XXXXXXXX)
python3 experiments/b2_stage.py "$STAGE/data"
(
  set -e
  cd "$STAGE/data"
  export PYTHONPATH=src
  python3 -c 'from splatgain.real.render import Renderer; Renderer("cpu")'
  python3 -c 'from splatgain.b2.png import compile_decoder; compile_decoder()'
  for variant in b3_risk top36_fill b3_raw; do
    for baseline in b1 tiled_b1; do
      stream=B
      if [ "$baseline" = tiled_b1 ]; then stream=both; fi
      python3 experiments/b2_timing.py --root work/real --models results/b3/models \
        --scenes bonn vista vista_new vista_b3 --pairs 6 \
        --baseline "$baseline" --variant "$variant" --stream "$stream" \
        --output "$OUT/${variant}_vs_${baseline}.json"
    done
  done
)
~~~

**b3_raw 是查看质量后的事后补测**，报告时与主方法 b3_risk、无网络对照 top36_fill 分开标注。对原始 b1 只有 B 侧启用逐行解码。对 tiled_b1 双方都启用，便于检查在相同工程优化下是否仍满足成本约束。

[计时程序](../experiments/b2_timing.py) 在 Linux 上按场景串行启动新进程，6 对按 AB、BA 交替，各 3 对，不剔除首帧。编译发生在计时前。墙钟和 CPU 核秒包含启动与退出，帧 P95 覆盖解码与更新，峰值 RSS 取子进程高水位。每个指标逐对计算 B/A，几何均值与中位数的单侧 95% 上界均须不超过 1。每个场景、每个对照分别核验四项。该检查只覆盖当前主机的 CPU 建图，离线监督、训练、GPU 评分和位姿估计另计。

## 10. 从 JSON 手工生成并核对数表

复核仓库已有数字只需[出表脚本](../experiments/b3_report.py)和[已发布的 JSON](../results/b3)。以下命令不重做建图、训练和计时，输出位置与版本库内的表分开。若一致，三个 cmp 均无输出。

~~~bash
python3 experiments/b3_report.py --folder results/b3 --out "$OUT/published_tables"
for table in quality contrasts resources; do
  cmp "results/b3/$table.csv" "$OUT/published_tables/$table.csv" || break
done
~~~

复查自己机器的结果时，将第 6 节的完整 quality.json 与第 9 节的 6 份计时 JSON 放在同一 OUT 中。脚本按“方法_vs_对照.json”取文件。不能缺少事后补测，也不能用别台机器的计时填补本地缺项。输出 CSV 若已存在，换新目录后再生成。

~~~bash
python3 experiments/b3_report.py --folder "$OUT" --out "$OUT/local_tables"
~~~

| 输出表 | 手工核查方式 |
|---|---|
| [quality.csv](../results/b3/quality.csv) | 按场景、策略、区域和阈值查行。四状态转移矩阵按过近、正确、过远、漏面排序。正确列合计减正确行合计应等于补回减损害，除以有效射线数乘 100 得 delta_pp |
| [contrasts.csv](../results/b3/contrasts.csv) | 在统一的 10 cm 全图尺度上，逐事件做方法减对照，按正、零、负统计胜平负并求和得到 frozen_net。另对两张连续终态的净正确数做差得到 rolled_net |
| [resources.csv](../results/b3/resources.csv) | 按场景、方法和对照查四项上界。passed 属于单项，all_passed 属于该组合的四项联合判定。六对计时时 upper_median 等于六个比值中的最大值 |

出表时会检查场景完整性、逐视角与全图计数、候选配额、配对输入、计时和评价的最终地图哈希。若失败，先定位首个不匹配的场景、策略或帧，核对清单、训练来源、解码方式和代码版本。跨机器耗时可以变化，不能用已发布的耗时作为本机复现实测。
