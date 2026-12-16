# v3 输入与深度标定

## 数据用途

[原站索引](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download)确认 fr1/desk2 是同一组桌子的另一次录制，fr1/room 包含经过这些桌子的回环，fr3/office 对应 freiburg3_long_office_household。七份 [归档回执](../results/v3/bench/inputs.csv)含文件大小和本次计算的 SHA256。fr1 四条全部属于同一开发环境，fr2/xyz 与 fr2/desk 共为一组，和 fr3 只作训练及管线诊断。未用开发、查询、扫描或动捕数据训练。没有把同一办公室的多次扫描称为多次独立泛化。

[文件格式](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats)给出预注册 PNG 的默认相机与换算。按原 640×480、深度码除 5000、RGB 时间戳、最近时间差优先的一对一同步、严格小于 20 ms。轨迹在配对上运行两次，一次用全部配对，另一次去掉编号 39、79 等查询帧。完整流永远不用于留出图评分。留出轨只在编号 0、8、16 等写图。全流与稀疏轨均以自身可匹配时刻计数。首个参考缺失的 fr3 以第 2 对共同有效传感器相机作离线坐标原点；有些只保留关键帧的终图实验另标第 8 对。fr2 的重复动捕时刻全组排除，不选更好的位置，详见[轨迹复核](V3_TRACK.md)。[TUM 评估依据](https://www.cvg.cit.tum.de/_media/spezial/bib/sturm12iros.pdf)中 ATE 在本实验按米制刚体对齐相机中心，RPE 用相邻有效配对间隔。我们另报首个有效参考系中的位置和朝向误差。这里不是 TUM 官方在线评测的分数。

[时间分层](../results/v3/calibration/strata.csv)中间隔取绝对值，失效取零深度比例，清晰度取灰度拉普拉斯方差，只是模糊的代理，受纹理影响。每条非查询流分别按四分位数划分，保留临界相等的样本，不跨失跟、留出和无参考间隔求相邻误差。desk 的大时差和小时差组平移 RPE 为 10.12 和 5.79 mm，深度失效高和低为 9.66 和 5.65 mm，清晰度最低和最高组为 7.33 和 7.75 mm。不能据此将失跟全归因于模糊。

[矩阵干预](../results/v3/calibration/sensitivity.csv)只改内参，不做额外畸变处理或尺度校准。在同一 fr1 的原投影评测中，改焦距和主点后相邻自主轨 desk 2 cm 从 26.77% 到 36.15%，room 却从 8.95% 到 6.46%。给定轨 desk 从 46.28% 到 33.27%。因此保留默认 525 方案，另记矩阵干预。该试验检验输入敏感性，未重新标定相机。

## VisTa3D 和 Bonn

[数据卡](https://huggingface.co/datasets/shaniaguo/VisTa3D)给出原始深度码除 1000、参考码除 256，CameraTrajectory.txt 是相机到世界的姿态。[论文数据构建](https://arxiv.org/html/2608.20740v2)说明用 RGB-D 模式 ORB-SLAM3 估计轨迹，再以结构光扫描补充物体几何。没有取得生成这些轨迹时实际使用的 ORB-SLAM3 深度因子和原始配置，不能用 256/1000 数值相等证明位姿倍率的来源。

[三段重放](../results/v3/calibration/vista.csv)各测 1、0.250、0.256，给定轨重建和冻结自主轨只换评分相机分开。原倍率双向共同支持重投影深度 MAE 为 44.47、106.66、162.15 mm，乘 0.250 后为 12.86、23.65、29.49 mm，乘 0.256 后为 12.86、23.56、29.39 mm。给定轨下桌面 2 cm 略偏好 0.250，另两段偏好 0.256；固定自主图三段的 2 cm 则均略偏好 0.250。这只能支持约四分之一的工作量级。

[Bonn 官方说明](https://www.ipb.uni-bonn.de/data/rgbd-dynamic-dataset/)给出空间预配准和静态标记变换。与此前实现相同，深度码除 5000，静态矩阵的左上 3×3 用极分解确定旋转，三奇异值平均为 1.0592904534。把这个值乘入深度是实验假设，未要求把平移一起缩放。以原始时间和八个已知查询位姿，从 54676774 个扫描点流式重新投影，按最近正 Z 处理遮挡。[本机哈希](../results/v3/calibration/scan.csv)与缓存全部一致。该结果不撤销此前不同环境的一像素差异。

[四臂共同的 1883895 个有效像素](../results/v3/calibration/bonn.csv)上，单位倍率无补偿和动捕补偿的绝对误差均值分别为 184.97 和 183.21 mm，乘静态倍率后分别 113.28 和 113.59 mm。静态尺度有影响，逐张时间补偿未使该汇总进一步改善。只比较相同支持，保留深度边缘、非边缘和过近过远。未出现扫描表面不代表传感器有错；这不是完美遮挡或外尺校准。无动捕分支的建图与[历史版本](S7_SENSOR.md)有明确区别。

## Replica 与受限访问数据

本次按 [Replica 研究许可](https://github.com/facebookresearch/Replica-Dataset/blob/main/LICENSE)使用 [NICE-SLAM 公布的渲染版](https://github.com/cvg/nice-slam/blob/master/scripts/download_replica.sh)。只读取 office2 及归档索引。首个场景包范围 1518530096 字节，SHA256 为 d9c5ee390b198b37a3dfced4f3f57cee6774bbfb39a3caaba8905629798aa2f0，逐成员校验 ZIP CRC。该序列是已打开的渲染开发样本，扫描场景来源与生成相机不能计为实时采集或最终确认。

[office2 数据表](../results/v3/replica/summary.csv)用 1200×680、焦距 600、主点 (599.5,339.5)、深度除 6553.5。整数为帧号，无物理时间。2000 对里留出 50，1950 个非查询均有自估位姿。给定与 C0 各写 250 张，投影导数限幅，给定与自主轨的 2 cm 为 97.29% 和 15.19%，命中 L1 为 1.36 和 13.19 cm，自主 ATE 8.71 cm。不得与真实 TUM 求混合平均。

没有发现可直接使用的 [ScanNet](https://github.com/ScanNet/ScanNet) 或 [ScanNet++](https://scannetpp.mlsg.cit.tum.de/scannetpp/) 授权数据。未代为签署条款或请求访问，未把不可用序列记成失败或零分。

## 复核命令

~~~bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B experiments/v3_tum_fetch.py --root "$TUM" --fetch
python -B experiments/v3_tum_audit.py "$TUM/rgbd_dataset_freiburg1_desk" --base work/base/desk_40/track.csv --output work/cal/desk --alternate
for source in bonn scan vista; do
  python -B experiments/v3_calibration.py "$source" --output "work/cal/$source.csv"
done
python -B experiments/v3_replica.py --folder "$REP" --fetch
seq="$REP/Replica/office2"
python -B experiments/v3_tum_track.py "$seq" --folder work/replica/holdout --holdout 40
python -B experiments/v3_bench.py "$seq" --arm C0 --track work/replica/holdout/track.csv --bounded --device cuda --out work/replica/C0
python -B experiments/v3_bench.py "$seq" --arm supplied --bounded --device cuda --out work/replica/supplied
~~~
