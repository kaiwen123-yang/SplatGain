# SplatGain 数据集检索与选用

2026-12-15 首轮收录 **89 条数据集、公开版本与基准记录**。每项列模态、时间与位姿、几何参考、划分、访问、许可、用途、限制和原始链接。按独立版本保留 MVImgNet 及其后续版、两类 ETH3D 任务等，合并三个跨表同名条目。数量不能理解为 89 个彼此独立、已下载或无条件可用的训练集。

| 可直接筛选的 CSV | 条数 | 主要用途 |
|---|---:|---|
| [真实室内和扫描](indoor.csv) | 22 | 与扫描对齐、表面误差、跨设备重访 |
| [机器人采集和轨迹](robotics.csv) | 22 | 位姿误差、时间差、长期定位 |
| [仿真及失效专项](synthetic_special.csv) | 24 | 可控干预、细杆、透明和反光对象 |
| [前馈重建、外观与户外](rendering_outdoor.csv) | 21 | 前馈先验、图像质量及扩展域，含一条暂停项 |

## 建议最先跑的三个实验

1. **能否分清位姿错和地图错。** 先取 [ICL-NUIM 客厅](https://www.doc.ic.ac.uk/~ahanda/VaFRIC/iclnuim.html) 同一路径的干净与加噪深度，另加受控相机偏转。对相同候选保存零扰动、仅位姿、仅深度、二者同时四组。以干净参考和模型射线评分。办公室没有同等参考网格。开发调试用单轨即可，跨轨仍属同一房间。
2. **能否在实采数据中保护旧表面。** [Bonn RGB-D Dynamic](https://www.ipb.uni-bonn.de/data/rgbd-dynamic-dataset/) 两条静态序列有 OptiTrack 轨迹与独立 Leica BLK360 点云。先核对坐标系和标记架，再测 static 与 static_close_far。用一段作输入，另一段可见重叠处作留出查询，分别记录已知与自估位姿。若再用动态片段，掩掉移动层与遮挡不明处。静态点云无法标注移动的人。建议同时复查 [MuSHRoom](https://github.com/TUTvision/MuSHRoom) 的 iPhone 长轨建图、短轨查询和 FARO，VR Room 保留为历史开发场景。
3. **薄结构被补回还是背景被遮住。** [VisTa3D 读取实测](VISTA.md) 已从实际数据包核对深度单位、帧表及掩膜。按物理对象隔离训练和留出，前景与邻侧环带分别计数。邻侧没有独立参考时另列同源一致性。细物体已扫描，但相机估计与注册偏差仍需量化。

这三个实验从干净状态、外部真值和特定失效三个角度构成最小证据链。若只做一个实采试验，优先选 Bonn 静态。尚未批量下载或启动上述完整序列实验。

## 下一层数据与具体问题

| 要检验的问题 | 数据和协议 | 要避免的误读 |
|---|---|---|
| 历史复现可比性 | [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) 三条历史序列按相同关联与双时间戳重新分组，新增房间盲测 | 动捕给相机轨迹，原传感器 Z 缺少独立扫描 |
| 动态遮挡和场景跨度 | [uHumans2](https://web.mit.edu/sparklab/datasets/uHumans2/) 的无人、不同密度配置，检查路线和 TF 是否一致 | 只在共同时间和可见静态区域比较，不能假定发布了完整真实扫描 |
| 复现在线 3DGS 文献 | [Replica](https://github.com/facebookresearch/Replica-Dataset) 加 [SplaTAM 数据说明](https://github.com/spla-tam/SplaTAM) 或明确的派生轨迹 | 原始房间网格和论文渲染的 RGB-D 包有不同相机、尺度与轨迹 |
| 新场景真值 | [ScanNet++](https://scannetpp.mlsg.cit.tum.de/scannetpp/documentation)、[ARKitScenes](https://github.com/apple/ARKitScenes)、[SCRREAM](https://github.com/Junggy/SCRREAM) | 按包核对独立扫描和真实输入。ScanNet++ 的 NVS 测试集不能直接当公开深度真值 |
| 新旧视角与延后更新 | [LILocBench](https://www.ipb.uni-bonn.de/html/projects/localization_benchmark/)、[OpenLORIS-Scene](https://lifelong-robotic-vision.github.io/dataset/scene) | 重访变化有可能是真变化。底盘、动捕和相机需做刚体转换 |
| 多视角教师与新视图 | [RealEstate10K](https://google.github.io/realestate10k/index.html)、[DL3DV](https://github.com/DL3DV-10K/Dataset)、[ACID](https://infinite-nature.github.io/) | SfM 深度及视频时间并非独立物理几何；按来源而非逐帧切分 |

## 论文里的训练和测试数据

以下依据论文实验段及表格回读。按数据使用目的列出，不把参考文献中恰好出现的名称也当作训练集。

| 论文 | 已核对的数据用法 | 对本项目的意义 |
|---|---|---|
| [DN-Splatter](https://openaccess.thecvf.com/content/WACV2025/papers/Turkulainen_DN-Splatter_Depth_and_Normal_Priors_for_Gaussian_Splatting_and_Meshing_WACV_2025_paper.pdf) | 室内主实验 MuSHRoom、ScanNet++ | 分开网格、渲染和独立扫描深度 |
| [GOFusion](https://arxiv.org/abs/2610.25261) | TUM 输入真值位姿测建图，uHumans2 估计位姿跑系统，另有实飞 | 两张表的定位难度不同，飞行不默认为可下载数据 |
| [Geometry-Aware Online Mapping](https://arxiv.org/abs/2608.14902) | TUM fr1/desk、fr2/xyz、fr3/office 与 Replica | 控制相机初始化、曝光及增密额度 |
| [EliGSiR](https://arxiv.org/abs/2609.20348) | 包含 Replica room2、两条 TUM、ScanNet 与 ScanNet++ 8b5caf3398 | 固定同一评测时刻，检查采集时与结束后两种质量 |
| [CalibGS](https://arxiv.org/html/2612.03163v1) | DTU 主几何评测，Replica、Tanks and Temples、Mip-NeRF 360 补充 | 分开候选受损代理和独立几何 |
| [iLRM](https://openaccess.thecvf.com/content/CVPR2026/papers/Kang_iLRM_An_Iterative_Large_3D_Reconstruction_Model_CVPR_2026_paper.pdf) | RE10K 与 DL3DV 训练，另测 ACID | 控制输入视图数、评测 split 与预训练暴露 |
| [Diff3R](https://arxiv.org/abs/2604.01030) | 已知位姿用 RE10K，未知位姿版混合 RE10K、ScanNet、ScanNet++、DL3DV、Hypersim、ARKitScenes 微调，在 RE10K 与 ScanNet++ 验证 | 真实几何测试要检查教师曾用哪些场景 |
| [Learn2Splat](https://arxiv.org/abs/2605.15760) | 使用 DL3DV 官方训练/测试场景划分 | 按真实优化时长做对比 |
| [ReMemSplat](https://arxiv.org/abs/2612.17335) | DL3DV 训练，评估含 DL3DV、Oxford Spires、TartanAir V2、ScanNet | 短片段结果不能外推为长序列保图 |
| [PixGR](https://arxiv.org/abs/2610.31908) | RE10K、户外 DL3DV，ACID 域外 | 将前馈图像指标和米制几何分开 |

## 获取与验收

- 检索从两套复现和近邻论文扩展到合成重放、扫描配准、薄结构、机器人重访、少视图与形状误差，优先论文、研究机构、作者仓库和数据卡。未覆盖所有在研、私有、失效或新发布资源。每个 download 字段是官方获取或申请入口，部分页面需登录；不是直接文件 URL 的承诺。
- 首轮对去掉片段后 134 个不同入口做 HTTP 小范围读取，126 个返回 200。状态码不能证明文件可用。Redwood 两个入口 TLS 未通过，Virtual KITTI 2 原页这次返回 404；DL3DV 许可与 OpenLORIS 下载页限流后从相应仓库原始文档核对。CO3D 门户在当前网络返回 400，另有官方仓库。Oxford RobotCar 两个入口本机未连通，[官方撤回公告](https://robotcar-dataset.robots.ox.ac.uk/downloads/) 仍可在索引中核对。
- 每次实际纳入实验必须在运行清单记明发布版本、文件哈希、许可、物理场景、时钟、曝光、长度单位、内外参与变换方向、有效视野、独立参考、无效区域、候选快照和评估流。协议与授权文件不得提交凭据。数据集许可不等于数据加载代码的开源许可。
- 形式验证可执行 python -m unittest discover -s tests -p test_catalog.py。远端网络可用性与本地结构测试相互独立。
