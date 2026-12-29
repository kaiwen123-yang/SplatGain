# 真实物体的学习与迁移检验

2026-12-29，北京时间。首次登记时只列过数据集的场地和物体名称，未检查这些新片段的深度、颜色、物体掩膜或评分。

## 冻结场地、物体和帧

用 [VisTa3D 数据仓库固定版本](https://huggingface.co/datasets/shaniaguo/VisTa3D/tree/6a24d271559ed378f8f0649fc6652a37e323c405) 和[获取程序](../experiments/v7_collection.py)。下面的物体名按实际文件夹前缀书写。

| 用途 | 场地 | 物体 |
|---|---|---|
| 训练 | cubicle | cicada、frame、markerholder、goat、motorcycle、electricbike |
| 训练 | kitchen | helicopter、mantis、pig、lion、forklift、kitchensign |
| 训练 | office | rooster、ship、shanghaitower、skyscraper、snake、flamingo |
| 训练 | outdoor | monkey、smallexcavator、mouse、dragon、forklift、kitchensign |
| 留出 | hallway | bluecable、pottedplant、trex |
| 留出 | meetingroom | wires、robot、butterfly |
| 留出 | lobby | rabbit、pterodactyl、horse |
| 留出 | stairs | wasp、woodenstand、loadertruck |

共 24 个训练片段、22 个不同物体名。留出 12 个不同物体，物体名与场地目录均与本表训练部分不相交。旧开发集已看过这些场地的其他物体，例如 hallway 的 Parasaurolophus。不能把新对象的结果称为从未接触过这些地点的独立验证，也不能把 12 个物体叫作 12 个场地。

- 搜索每段最早 200 个姿态中时间戳和规定通道齐全的第一个连续 24 姿态窗口，不以姿态质量、难度或可得分点数选帧。每四帧前三个写入，最后一个查询。无可用窗口则记录缺失，不通过地图评分替换对象。只要原索引和通道可恢复，下载故障可重试。
- 相机与深度沿用[旧输入约定](V3BX_SCANS.md)。主组相对平移乘 .256，参考码除 256，原生深度码除 1,000。该标度未获得作者确认。场景背景参考与采集有同源性，另列独立物体参考及周边。
- 模型只接收写入的 RGB、深度和给定相机。训练组可以用写入时刻的参考通道产生标签，单独保存，前向输入不得包含参考、分割掩膜或查询图。训练组留出的六个相机可以作训练监督或开发验证，不能报告为外部验证。留出组不下载写入时刻的参考深度和掩膜，只核对查询文件的字节摘要，制图前禁止打开查询内容评分。
- 固定数据清单、角色和文件摘要。原始图像、位姿、可逆地图及训练目录保留在 D57。GitHub 只同步代码、数字表和说明。

## 判定

主要比较原公开模型的 protected、等预算解析更新、学习后的相同候选和更新规则。至少同时提供池化、外置求解和局部预测器。保留完整的三种子，发布程序只有原公开权重 11 号，单独注明。对照能运行时再给独立 GOFusion。大模型选择、候选、冻结测试入口和具体模型标识必须在留出评分前发布。没有窄结构的片段也要报告。只对已交付的同一图记录评分和资源。

1. 同时给出每段和每场地的物体 3 px 与 7 px 正确数及分母，另报总命中数。没有物体分母用 NA。三点需同方向同时满足三次深度误差和真实前后差。
2. 按物体 2 cm、10 cm、外环假前景、内部完整表面新增破坏与救回检验错误开孔。全图 2 cm、10 cm、漏面、过近、MAE、PSNR、SSIM、LPIPS 和点数成本分别报告。不能以命中增多掩盖实体损伤或覆盖下降。
3. 比较同输入、同候选的各项网络收益。若普通池化或外置求解能稳定复现，则第一项缺少证据。迁移改进须同时看单种子和场地反例，不能靠同场地帧数放大。
4. 真实走廊两种起点和三折为已用开发材料，按净收益、损害、过近及漏面复查最终候选，单独核对保护起点第二折。给定姿态的窄物体试验不代替实机或自主估姿，四段合批时钟不代替单段冷启动。

## 输入核对与训练内部划分

[清单](../results/v7/collection.csv) · [缺失](../results/v7/collection_missing.csv) · [训练输入](../results/v7/object_train_inputs.csv) · [留出输入](../results/v7/object_held_inputs.csv) · [外部运行](../results/v7/object_held_external.csv)

固定版本 [pterodactyl 的数据目录](https://huggingface.co/datasets/shaniaguo/VisTa3D/tree/6a24d271559ed378f8f0649fc6652a37e323c405/lobby/pterodactyl_lobby/data)缺少 data/intrinsics.npy，单文件请求返回 404。其余来源存在不同内参，不能借用。保留该行 NA，不替换。24 个训练和 11 个留出片段首个窗口可用，共核对 2,754 个 PNG 的字节摘要。留出 11 段 198 个写入、66 个查询。11 段 GOFusion 均完整返回 18 帧，未据此认定地图胜负。

训练材料内固定 cubicle_frame、kitchen_mantis、office_ship、outdoor_mouse 四段为内部验证。其余 20 段参与优化，未使用这四个物体名。数据量及反例已可见，内部选择不属于独立验证。每组 40 个窗口，每窗 18 个视角。真实、相机变化、混合变化三组同批。每种子 4 轮共 9,600 步。大型模型 43,185,858 个参数，六种设置和三个种子，另训局部 170,774 参数对照的三个种子。首批训练开始时，11 段留出的查询内容尚未用于评分。

## 增加同分辨率对照

[全分辨率外部运行](../results/v7/object_held_full.csv) · [程序](../experiments/v7_fullref.py) · [核对](../experiments/v7_compcheck.py)

仍按登记的同 18 次写入。将固定图像通道从原始 640×480 直接输入 GOFusion，验证逐帧重读和原稀疏网格的同一像素关系。外部相机与深度配置按各段的原始内参恢复，所有时间戳及相机文件相同。使用原二进制和原地图参数，不为物体调参。11/11 全部返回且位姿逐项符合。增加的全分辨率对照和 160×120 对照并列，均不参加内部选择。
