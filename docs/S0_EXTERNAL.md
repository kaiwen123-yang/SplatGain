# GOFusion 独立运行与冻结地图评分

[现行规划](IROS_SYSTEM.md) · [独立启动](../experiments/s0_external.py) · [留出评分](../experiments/s0_score.py) · [关闭计数审计](../experiments/s0_audit.py) · [几何](../results/s0/geometry.json) · [颜色](../results/s0/rgb.json) · [帧计数](../results/s0/audit.json)

2026-12-15，本机 WSL、RTX 5080 Laptop，源树版本 9b20f36，预编译二进制 SHA-256 前缀 02d23450bf9d。程序与 SplatGain 分进程，未导入其地图做建图或训练。四段均已用于开发。这里只看给定位姿、无事后全局优化的终态。没有测试 NX、同功耗、同总时长或自主跟踪对比。

## 固定工作量与失败记录

沿用现有 96 张建图和 32 张查询，原分辨率 640×480。先只用建图帧。RGB 取原 uint8，有效 Z 限于 0.12–8 m，转为 uint16 毫米。Bonn 原位姿，三段 VisTa3D 相对首帧平移乘 0.256。保留相邻时间差，所有时间戳加固定偏移，两个灰度槽均指向同一 RGB 数据。固定相机内参、时间、深度与外参指纹。--gt-poses 为程序接口，这些给定位姿含估计误差。没有双目或独立真值声明。

沿用 TUM 模板并适配上述内参、深度与裁剪。关闭全局优化。RGB 关闭几何损失，DN 同时开启深度与法向监督。两组均接收 RGB-D。每场各一次，RGB 先运行，记录进程墙钟时间、CPU、峰值 RSS、软件上报 GPU 量和积分计数。软件计时不等于进程计时，亦不等于设备功耗。初期还在 160×120 做过接口试跑，桌面、Bonn 有前端警告，走廊缺关键点，进度停在 61%，只终止了本次停滞进程。该配置不纳入下表，未据此声称原方法不支持低分辨率。

| 场景 | 输入 / RGB 实际积分 / DN 实际积分 | RGB / DN 终态点数 | RGB / DN 墙钟 s | RGB / DN 10 cm 正确率 | RGB / DN 5 cm 正确率 | RGB / DN PSNR dB |
|---|---|---|---|---|---|---|
| Bonn | 24 / 24 / 24 | 29344 / 29370 | 4.47 / 4.39 | 64.78% / 69.37% | 49.41% / 50.99% | 16.55 / 16.83 |
| 桌面 | 36 / 36 / 36 | 18154 / 18180 | 5.91 / 5.51 | 80.62% / 84.08% | 68.34% / 72.30% | 19.29 / 19.30 |
| 走廊 | 18 / 17 / 17 | 24189 / 24190 | 4.79 / 4.98 | 58.42% / 60.99% | 46.93% / 49.59% | 17.42 / 17.12 |
| 厨房 | 18 / 17 / 17 | 39145 / 39145 | 4.54 / 5.15 | 34.21% / 41.46% | 16.65% / 21.69% | 15.54 / 15.49 |

**为何要单列积分。** 最初把 save_iteration_frames 当成必须等于输入帧数的断言，低分辨率首跑暴露了不等现象。复核后分别核验原时间戳、GS 位姿、实际积分、最终输出与丢包。640×480 的八条轨迹给定相机摘要均对上；走廊与厨房四次在关闭时各清空了一个未整合的深度包。两段的日志分别还有 3 和 2 次前端初始化匹配不足。不能用 18 张渲染输出或 18 行导出位姿证明全部积分。

按本地 GOFusion 的 okvis_multisensor_processing/src/SubmappingInterface.cpp 第 2651、3869 行，保存迭代字段来自积分计数。3974–4011 行有关闭时队列清理。3749–3825 行重新按 RGB 索引渲染。根据状态队列的时间戳与深度消费边界推断，残留很可能是末张，未取得逐帧积分清单，不能认定已查实具体帧。两个不完整场景只用于诊断。Bonn、桌面虽帧数相符，也未证明程序内部每项处理等价。

## 两种评分各自测什么

- **几何**统一用 [SplatGain 分块光栅器](S1_TILED.md) 的 0.5 累计不透明度首表面。外部程序导出世界系合并 PLY，四元数 WXYZ，尺度和不透明度为未激活参数。忽略颜色，读出未命中仍记错。不是 GOFusion 自带占据地图指标。外部几何用 CPU，内部采用已经核验的同公式 CUDA，不能以两端评分时间比推理效率。
- **颜色**通过本机已有的独立 C 接口加载外部模型，保留球谐颜色与原渲染器。每份地图取首、中、末三个建图视角，对照原应用输出的 8 位图像，24 次最差平均通道差低于 0.003/255。留出图像汇总所有 RGB 像素均方误差后取对数。SplatGain 输出是浮点，背景和量化不同，属于各自实际输出的外观比较。不能拿 3DGS 读取的深度矩冒充首表面。

## 复算

需要 Linux 编译好的外部二进制及 TUM 模板。INSTALL 对应已有的本地工作目录，含 src/GOFusion、build 及 capture_eval 下的可选本地渲染桥。专业阅读者可直接复核公开统计。原始片段、私有构建与生成的地图没有随仓库发布。RGB 的本机桥不是上游通用命令；没有兼容库时仍能运行建图及独立几何评分。所需 ABI、参数位置与校验见 s0_score.py。使用新的 RUNS 和 OUT 目录。

~~~bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for scene in vista_new vista_b3 bonn vista; do
  python3 -B experiments/s0_external.py --install "$INSTALL" --scene "$scene" --stride 1 --run "$RUNS/$scene" --modes rgb dn
done
python3 -B experiments/s0_score.py --runs "$RUNS" --output "$OUT/geometry.json"
python3 -B experiments/s0_score.py --runs "$RUNS" --bridge "$INSTALL/capture_eval/official_render.so" --output "$OUT/rgb.json"
python3 -B experiments/s0_audit.py --runs "$RUNS" --folder "$OUT"
python3 -B -m unittest discover -s tests -p test_s0_external.py -v
~~~

另需 OpenCV、SciPy 和 GNU time。计时和外部优化具有波动，不能要求全新运行产生相同的地图哈希。保留每次独立回执，禁止按得分挑选运行。
