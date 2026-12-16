# S8-F　独立基线完整积分及复测

2026-12-16 · [主规划](IROS_SYSTEM.md) · [原 S0 记录](S0_EXTERNAL.md) · [独立构建](../experiments/s8_trace_build.py) · [记录程序](../experiments/s8_external.py) · [留出评分](../experiments/s8_external_score.py) · [48 张末图明细](../results/s8/external_geometry.csv)

**已在独立诊断版本连续两遍核对所有积分帧，但补齐帧数不保证质量提高。** 使用干净的 GOFusion 9b20f36 及其已有编译配方，单独生成带时间戳的程序和两个调度变体，原源码、对象库和原程序均未替换。输入、内参、给定位姿、RGB 与深度哈希和两套配置逐一核对 S0。仍是原配准 Bonn，上游 VisTa3D 平移乘 0.256。不能拿这里的结果和 S8 无动捕 Bonn 自主实验横比。

## 检查办法

只对已完成的高斯积分调用、每包积分计数和关闭时清空的深度记录时间戳。核对 RGB 与深度对应同一输入、时间戳唯一、积分顺序、累计计数、配置、地图点数和提供的完整位姿。记录的是程序已处理的包，不表示每一个像素均使高斯参数改变。给定 24、36、18、18 个建图输入，每轮两种监督共 192 包。所有设定保留未触发初始化、积分缺失及失败分母。首次独立启动因临时程序目录缺少词典退出，按原构建补齐小型词典后才有正式结果。

| 变体，每种独立运行两遍 | 第一遍 | 第二遍 | 识别出的未积分类别 |
|---|---:|---:|---|
| [b](../results/s8/external_b.json)、[c](../results/s8/external_c.json) 只加记录 | 184/192 | 185/192 | 走廊、厨房的 RGB 漏 0023，深度法向监督漏 0022 和 0023。Bonn 深度法向漏 0098，桌面有一遍漏 0047 |
| [d](../results/s8/external_d.json)、[e](../results/s8/external_e.json) 等待发布队列消费 | 188/192 | 188/192 | 走廊、厨房两套监督都还漏 0023 |
| [f](../results/s8/external_f.json)、[g](../results/s8/external_g.json) 再接纳同一时刻的下一个深度包 | 192/192 | 192/192 | 无，16 个空间、配置与遍次组合都核对通过 |

独立构建有两个明确差别。首先，在前端停止接收发布队列之前，等已入队数据被取出，至多 5000 次，每次睡眠 1 ms。保存等待前队长、轮询次数和结束队长，所有新增试验都在上限内完成。其次，阻塞模式的本次深度包允许时间戳小于等于当前状态，而同一状态继续读下一包时，原判断在时间戳相等时就停止。将第二处的停止条件由大于等于改为严格大于。此处可能改变较早时刻的分组和优化顺序，并非只补最后一张图。未做仅改第二处的全因子，不能给出各机制独立贡献，也没有把诊断程序称为原始基线。

## 完整积分对质量的影响

每次独立加载保存的合并 PLY，统一用 CPU 640×480、累计不透明度 0.5 命中的几何评分。每种条件 32 张不同的查询，表中合并两遍均以有效射线数为权。RGB 表示关闭深度和法向监督，DN 表示二者开启。两者均接收 RGB-D。

| 处理 | RGB 正确 10 / 5 cm | DN 正确 10 / 5 cm | DN 过近 / 漏面 |
|---|---:|---:|---:|
| 只记录 | 63.7184% / 49.9954% | 67.6253% / 52.8228% | 12.9499% / 7.3918% |
| 等发布 | 63.7245% / 49.8812% | 68.0291% / 53.2184% | 12.9153% / 7.0324% |
| 等发布及同时间戳 | 62.6682% / 48.9266% | 67.3306% / 52.5871% | 14.1552% / 6.7464% |

从等发布到完整积分，走廊 DN 的 10 cm 正确率由约 61.03% 变为 57.08%，厨房由 41.47% 变为 41.83%。记录显示处理顺序和地图质量需要共同检查，无法识别丢失一张特定图的纯边际效应。原 S0 二进制和原数值单列。这一轮未复核外部颜色、NX、持续供电、真实传感器时钟或整机能耗。没有按最高分选基线。SplatGain 不读取外部点云参与自身估计或训练。

## 本地复核

需要已授权且可信的本地 Ninja 构建、S0 相同依赖和四份开发片段。INSTALL 指原安装根目录，RUNS 和 OUT 为选定的新实验根目录和汇总目录。所有构建产物、外部源码和图像保留本地。脚本会执行已有编译、链接配方。仅对固定的源码哈希适用。

~~~bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B experiments/s8_trace_build.py --install "$INSTALL" --target "$OUT/trace"
python3 -B experiments/s8_trace_build.py --install "$INSTALL" --target "$OUT/drain" --drain
python3 -B experiments/s8_trace_build.py --install "$INSTALL" --target "$OUT/equal" --drain --include-equal
for tag in b c d e f g; do
  case "$tag" in b|c) bin=trace ;; d|e) bin=drain ;; f|g) bin=equal ;; esac
  python3 -B experiments/s8_external.py --install "$INSTALL" --build "$OUT/$bin" --folder "$RUNS/sg-s8-trace-$tag" --output "$OUT/external_$tag.json" vista_new vista_b3 bonn vista
done
python3 -B experiments/s8_external_score.py --runs "$RUNS" --source "$OUT" --output "$OUT/external_geometry.csv"
python3 -B -m unittest discover -s tests -p test_s8_external.py -v
~~~

计时、调度和体素更新均可能波动。重新运行可验证时间戳守恒，不能假定新一轮的地图摘要或丢帧数与此轮完全一致。
