# TUM 多序列同轨建图对照

2026-12-17 北京时间 · [两轮结论与视频导读](V3D_FINDINGS.md) · [唯一规划](IROS_SYSTEM.md) · [首段 desk 的口径](V3C_DESK.md) · [输入与缺失清单](../results/v3c/series/plan.csv)

[交互式对比](../results/v3c/series/compare.html) · [各段明细](../results/v3c/series/detail.csv) · [七段等权](../results/v3c/series/macro.csv) · [每段差值](../results/v3c/series/contrasts.csv) · [新增六段与敏感性](../results/v3c/series/sensitivity.csv)

## 实际结果

本轮新增 48 次正式建图，另沿用 fr1/desk 已封存的 8 次。每段两边均四次成功，同一外部构建、同一配置、同一 C7 相机。下表每格先列 SplatGain，再列 GOFusion，误差与时间越低越好。两列帧数为每轮每法用量。

| 序列 | 写入 | 有参考查询 | 深度 L1 cm | 2 cm 正确率 % | 漏面 % | 程序耗时 s | 显存增量 MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| [fr1/desk，前次](../results/v3c/desk/summary.csv) | 72 | 14 | 7.33 / 17.65 | 29.71 / 11.53 | 1.33 / 2.14 | 7.27 / 14.46 | 1592 / 1944 |
| [fr1/xyz](../results/v3c/series/1_xyz/equal/summary.csv) | 99 | 19 | 5.93 / 6.65 | 41.90 / 40.44 | 0.93 / 0.41 | 7.65 / 18.73 | 1680 / 1868 |
| [fr1/desk2](../results/v3c/series/1_desk2/equal/summary.csv) | 59 | 15 | 12.39 / 51.70 | 24.19 / 2.08 | 7.25 / 17.56 | 6.44 / 12.01 | 1518 / 1819 |
| [fr1/room](../results/v3c/series/1_room/equal/summary.csv) | 169 | 33 | 34.23 / 41.78 | 8.05 / 2.00 | 9.71 / 48.83 | 13.77 / 22.78 | 2194 / 2429 |
| [fr2/xyz](../results/v3c/series/2_xyz/equal/summary.csv) | 452 | 90 | 4.91 / 6.47 | 62.49 / 46.04 | 0.10 / 0.01 | 21.35 / 97.92 | 3338 / 2565 |
| [fr2/desk](../results/v3c/series/2_desk/equal/summary.csv) | 362 | 54 | 32.94 / 28.80 | 12.91 / 10.70 | 0.87 / 0.03 | 28.24 / 100.33 | 3118 / 2945 |
| [fr3/long_office_household](../results/v3c/series/3_long_office_household/equal/summary.csv) | 311 | 62 | 12.10 / 14.36 | 37.43 / 28.43 | 0.26 / 0.03 | 27.61 / 81.13 | 2962 / 2859 |
| 新增六段等权，帧数合计 | 1452 | 273 | 17.08 / 24.96 | 31.16 / 21.62 | 3.19 / 11.14 | 17.51 / 55.48 | 2469 / 2414 |
| 七段等权，帧数合计 | 1524 | 287 | 15.69 / 23.92 | 30.95 / 20.17 | 2.92 / 9.86 | 16.05 / 49.62 | 2343 / 2347 |

- **新增六段。** 自研 5 段命中误差更低，6 段 2 cm 正确率更高，全部程序耗时更短。将六段程序耗时中位数相加得到 105.07 和 332.89 秒，约节省 68.4%。单帧渲染 P50 却有 5 段 GOFusion 更快。自研平均显存高 2.2%，平均进程内存为 3230 和 3685 MiB。自研平均使用 33.95 万个高斯，对方为 15.56 万个。GOFusion 在 4 段上 PSNR、SSIM 和 LPIPS 都更好。
- **长序列的反例。** fr2/desk 两边共同命中的误差为 32.91 和 28.52 cm。自研的 2 cm 正确率虽高，但 10 cm 正确率、边缘质量、彩色质量及覆盖均落后。原始投影下两者误差接近 2 m。fr2/xyz 上自研几何较好，PSNR 却低约 3.91 dB，显存多约 773 MiB。两条 fr2 和 fr3 的 D5 只访问 96 个不同建图视角，GOFusion 的关键帧数中位分别为 321、327 和 285.5，两种计数含义不同。
- **异常与敏感性。** [room 原生导出](../results/v3c/series/native/1_room_equal.csv)的 169 个预跑视图中，编号 61 至 101 的 41 张图像 RGB 全零，实拍均非零。正式 4 轮 × 33 个留出计数中 36 个 GOFusion 全部漏面。该异常在重载前也存在，根因未判定。额外的 [desk2 恢复轨失败回执](../results/v3c/series/recovery.csv)显示两种 GOFusion 构建在预跑时均积分 77/78 帧，丢失源编号 616 后最终 BA 报 std::out_of_range、map::at 并中止。失败组未参与胜负或速度均值。
- **不依赖这两段时的差距。** 在七段中排除 room 后，命中 L1 为 12.60 和 20.94 cm。同时排除 room 和 desk2 后，剩余五段为 12.64 和 14.79 cm，差距由 34.4% 缩至 14.5%。五段 2 cm 正确率为 36.89% 与 27.43%，但平均漏面率为 0.70% 与 0.52%，PSNR 为 13.40 与 14.87 dB，显存为 2538 与 2436 MiB。不能把整段均值解释成各项均有优势。

## 研究问题与边界

将 fr1/desk 已登记的比较扩展到其它六条 TUM RGB-D 序列。比较接收相同图像与相同相机轨迹后，两套程序能得到怎样的末图、要花多久、消耗多少内存。主表复用 fr1/desk 的四轮结果，另外计算只含新增六段的平均。fr1 的四条序列共用办公环境。fr2 和 fr3 在既有研究中用于训练或开发。轨迹不是相互独立的新物理空间，四轮重复只反映同一输入的波动。

- SplatGain 继续使用已冻结的 C7 自估轨迹，按原始编号 0、8、16… 试融合，D5 在末图做 32 步优化。首帧后每次新增上限 3072，初始融合每个方向按 4 取样，优化和评估为 640×480。三组视角循环调度，每步最多三个不同视角，因此 32 步最多访问 96 个不同视角。这次没有使用学习算子。
- GOFusion 独立二进制沿用上轮完整积分修正版，开启深度及法向监督，全局高斯优化 20 次。核对源码版本、二进制、配置摘要、外部回执、积分时间顺序和每个返回相机。未使用外部代码构建自研系统。输入通过外部位姿接口，实际数值取自同一冻结的 C7，未给任一方法参考位姿。
- 传感器 PNG、内参、时间和位姿在同一场景内对齐，逐次核对联合摘要。保留两侧原生内部处理。原始 RGB 时间与深度按 20 ms 容限一一配对；第 39、79、119… 对提前隔离，不参与跟踪或更新。封图后以首个可配对的实际传感器输出确定共同原点，fr3 为第 2 对，其余为第 0 对。没有用真值全轨对齐补偿地图。
- fr1/desk2 原 C7 在 605 个非查询时刻中输出 451 个姿态。主表在预定 78 个写入时刻有 59 个双方可用，原编号保留。恢复轨使用另外封存的 recovery C7，双方均以恢复后的轨迹重跑。它只作补充，不作为第八条独立序列。fr2/desk 的 72 个留出时刻中 18 个缺参考。保留缺失行，54 个共同视角评分，所有可用自主相机仍参与建图。

## 如何读结果

- 单段精度先在该段所有有参考的查询上汇总，随后对四次取平均。PSNR 由总 RGB 平方误差计算，SSIM 和 LPIPS Squeeze 对查询取均值。颜色采用各自原生渲染，预跑时在三张建图图像上核对 GOFusion 的重载一致性。额外逐帧检查预跑直接导出的 PNG，用以核实可见性问题。
- 主深度按相同 Tiled 限幅投影，在累计不透明度首次达到 0.5 时取中心深度。命中误差只计有预测的位置。共同命中只计同轮同一像素两边都有预测的位置。某个视角没有共同表面时，不给它虚构一个零误差。漏面率、以传感器有效深度为分母的阈值正确率及缺失罚值仍会反映这次失败。缺失罚值按 1 m 记账；边缘正确率分母为传感器有效的深度边缘。另测未限幅投影，以及同命中掩膜上的透明度加权平均深度。
- 在 D54 的 RTX PRO 6000 Blackwell Server Edition 独立进程轮流执行，限定同一组 8 个逻辑 CPU。每种方法先跑一次预检，再按 SG、GO、GO、SG、GO、SG、SG、GO 四组执行，分别表示 SplatGain 和 GOFusion。进程墙钟包含启动、图像解码、建图、终态优化和原生保存。去掉独立打包、共同轨迹生成、额外预览和事后评分。GOFusion 的[程序入口](https://github.com/Bennnoo/GOFusion/blob/9b20f36beeb2fa42d4a5fbaac394582c37e1af5f/okvis_apps/src/okvis2x_app_synchronous.cpp)在外部位姿模式仍执行内部估计器和配置中的最终 BA，最终高斯优化接收给定轨迹。这部分工作计在程序时间中。双方内部算法、计算量、地图规模和输出格式有差异。程序总体时间不能解释成两个优化内核的同工作量速度。
- 建图吞吐量为实际积分帧数除以该次程序墙钟。渲染预热 10 次后，遍历各自相同的所有有参考相机，测量 RGB8 到主机的时间，排除写盘。每段时间和资源用四次中位数。NVML 每约 10 ms 采样一次，报告相对启动前空闲基线的峰值显存增量，短时尖峰可能漏采。RSS 和累计 CPU 时间由 wait4 读取。跨段对段级统计等权，另列总时间。计时均为工作站程序测量，不代表端到端实时速度或机器人板端结果。

## 命令与校验

环境和独立外部依赖沿用 [desk 说明](V3C_DESK.md)。TUM 含七个 rgbd_dataset_freiburg* 目录。TRACKS 下使用 desk、xyz、1_desk2、1_room、2_xyz、2_desk、3_long_office_household 及 recovery/1_desk2 中的 C7/track.csv。GO、L 和 BRIDGE 指向前轮外部构建及配套运行库。以下入口可以复现各次独立进程。测试期间先做建图和原生渲染，再在计时之外并行复算深度。所有计时任务均与图像评分错开。

~~~bash
export PYTHONPATH="$PWD/src:$PWD:$PYTHONPATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B experiments/v3c_series.py manifest --tum "$TUM" --tracks "$TRACKS" --folder work/plan
python -B experiments/v3c_batch.py --tum "$TUM" --tracks "$TRACKS" --install "$GO" \
  --libraries "$L" --bridge "$BRIDGE" --out work/runs \
  1_xyz 1_desk2 1_room 2_xyz 2_desk 3_long_office_household 1_desk2_recovery
python -B experiments/v3c_native_check.py --run work/runs/1_room/equal/warm/01_go --out work/room-native.csv
python -B -m unittest discover -s tests -p 'test_v3c*.py' -v
~~~

v3c_series.py 的 scores 输出按原样分目录存放。v3c_across.py 复核输入、正式试验顺序、真实积分、GPU 采样、渲染视角、共同支持和摘要；v3c_board.py 生成总表、独立 HTML 和敏感性统计。去掉 room、同时去掉 room 和 desk2 均为事后诊断，不改变主表，也不重新选种子。

~~~bash
python -B experiments/v3c_across.py --out work/tables
python -B experiments/v3c_board.py --fonts "$FONTS" --out work/tables
~~~

## 七段合成回看

按表中顺序，每段 18 秒。每段固定用第一轮两张末图，在能配对参考的相机序列上等距取 240 个视角，随后按时间顺序播放这一段的全部可评分留出视角。片中深度标签逐张核对正式计数，画面下方为该段四轮结果。播放速度不能代替实测吞吐。标成紫色的位置是传感器有深度而地图无命中。无参考的视角不补帧、不填分。

~~~bash
python -B experiments/v3c_reel_source.py "$SCENE" --tum "$TUM" --tracks "$TRACKS" \
  --folder "work/runs/$SCENE/equal" --out "work/local/${SCENE}_equal"
~~~

对七段分别执行，desk 指向已有的测量和读出目录。只在私有工作目录保留素材和成片。制作机使用系统语音、中文字体、Pillow、OpenCV 和 FFmpeg。

~~~powershell
./experiments/v3c_reel_voice.ps1 -Output work/local/speech
python -B experiments/v3c_reel.py --out work/local --fonts "$FONTS" --finish --voice
~~~
