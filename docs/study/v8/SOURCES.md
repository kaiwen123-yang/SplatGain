# 论文中可以引用哪些结论

[主规划](../../IROS_SYSTEM.md) · [早期发展、历次反例与十二月工作](../../V8_REVIEW.md) · [六段开封规则](../../V8_TRANSFER.md) · [本文计算](../../V8.md)

以下按主张回到作者论文、摘要或数据发布者核对。引号内只留便于定位的一小段原文。第三列标明这段话可以支撑的范围，最后一列记录不能推导的项目结论或要补的实验。同一次研究会话的核对不构成独立同行评审。以 arXiv 为入口的记录不据此推断录用状态。

## 3DGS、跟踪和对照条件

| 原始来源 | 原文定位 | 允许的用途 | 对本文的限制 |
|---|---|---|---|
| [Kerbl 等，3D Gaussian Splatting](https://arxiv.org/abs/2308.04079) | 摘要 “optimizing anisotropic covariance” | 各向异性高斯及可见性渲染有成熟基础 | 单独用各向异性高斯不构成研究贡献 |
| [Matsuki 等，Gaussian Splatting SLAM](https://arxiv.org/abs/2312.06741) | 摘要 “camera tracking for 3DGS using direct optimisation” | 通过高斯表示直接跟踪有先例 | 当前自研计时采用共同的 RGB-D 轨迹生成流程，不能声称该速度来自神经跟踪 |
| [Huang 等，2D Gaussian Splatting](https://arxiv.org/abs/2403.17888) | 摘要 “a set of 2D oriented planar Gaussian disks” | 贴面表示、射线求交与法向一致性已有研究 | 本文三维空间检查仍受查询相机和可见性影响 |
| [Bu 等，GOFusion](https://arxiv.org/html/2610.25261v1#S4) | 实验与实飞 “3DGS optimization was executed on a ground station” | 外部论文的实飞优化与补充材料的机载降分辨率展示要分开 | 只用我们在同一台工作站重跑的时钟。本文早期使用的对照调用与当前完整准入对照也要分开 |
| [Sturm 等，TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) | License “Unless stated otherwise” 与 “CC BY 4.0” | 署名、标明处理与链接许可，参见[基准原文](https://cvg.cit.tum.de/_media/spezial/bib/sturm12iros.pdf) | 不能把该许可延伸至别的数据集或私人实采 |
| [Guo 等，VisTa3D](https://arxiv.org/abs/2608.20740) | 摘要 “laser scanning of thin objects” | 该基准涉及真实细物体与扫描参考 | 此处分析使用已存深度、分割和原有变换约定，不自动获得经过复标的实际物宽 |

## 相机与地图能否共同更新

| 原始来源 | 原文定位 | 已有机制 | 本项目必须额外证明什么 |
|---|---|---|---|
| [Sünderhauf 与 Protzel，2012](https://nikosuenderhauf.github.io/assets/papers/IROS12-switchableConstraints.pdf) | 第 2 页 “The switch variable is governed by a prior factor” | 在图优化中切换有疑问的约束并加先验 | 第 82 节的开关项本身已有相近思路。需看归属新点、旧面柔度和反馈是否共同改善交付物 |
| [Teed 与 Deng，DROID-SLAM](https://arxiv.org/abs/2108.10869) | 摘要 “updates of camera pose and pixelwise depth through a Dense Bundle Adjustment layer” | 将相机和深度求解放入迭代网络 | 要在同信息、同终图写法下比较外置解，不能只展示求解可微 |
| [Borghi 等，CR-GS SLAM](https://arxiv.org/abs/2612.06255) | 摘要 “cluster-robust sandwich estimator over image tiles” | 对同一片区域内的相关误差调整信息矩阵 | 第 93 节的分区封顶不提供这种协方差保证，不能把权重或方程条件数写成校准置信度 |
| [Liao 等，ProbProj](https://arxiv.org/abs/2612.18122) | 摘要 “propagates its covariance to projected splat centers” | 相机不确定性可以显式传播到投影 | 我们的条件导数在固定配对和可见性下成立，尚无分布校准实验 |
| [Lan 等，PanoGS-SLAM](https://arxiv.org/abs/2612.43588) | 摘要 “propagates corrections to camera poses and Gaussians” | 全景相机的子图修订会共同更新相机和高斯 | 此处比较的是针孔 RGB-D、新点刚体归属与局部更新。尚无同轨迹长距离闭环验收 |

## 学习优化、重访和结构变化

| 原始来源 | 原文定位 | 可以引用的事实 | 对应审查 |
|---|---|---|---|
| [Pearl 等，Learn2Splat](https://arxiv.org/abs/2605.15760) | 摘要 “a learned optimizer for 3DGS” | 有学习的高斯优化器和长时训练 | 需用相同训练量、反馈消融和实际地图证明增益 |
| [Chen 等，GradSplat](https://arxiv.org/abs/2610.38951) | 摘要 “gradient-conditioned Gaussian refinement within its forward pass” | 前向内可利用输入损失梯度改进高斯 | 不能把求导放进网络概括为新增贡献 |
| [Kim 等，Unified Loss-Aware Density Control](https://arxiv.org/abs/2611.02044) | 摘要 “splitting, cloning, and opacity decay” | 三类结构操作的目标变化有局部估计方法 | 线性代理和实际量化后重绘分别报告 |
| [An 等，ReMemSplat](https://arxiv.org/abs/2612.17335) | 摘要 “by rendering and by token selection” | 读取已有地图并在薄弱处新增查询 | 固定来源、恢复候选和旧面支持后再比较消息 |
| [An 等，HistGeo-SLAM](https://arxiv.org/html/2612.34292v1) | 图 2 “confidence, depth agreement, and reprojection support” | 水下单目场景使用历史几何准入 | 实验模态不同，不能把作者结果外推到本项目走廊 |
| [Bao 等，SplatAdam](https://arxiv.org/abs/2612.37051) | 摘要 “A Gaussian with zero gradient can still move under Adam” | 零梯度时动量仍可能影响几何 | 本文局部步数控制单列，其有效性依据实测，未声称复现这个优化器 |
| [Jeong 等，LMnOP](https://arxiv.org/abs/2611.30102) | 摘要 “the others are also removed at random” | 多点同时变化会改变单点重要性 | 第 75 至 79 节用的是确定性、固定射线参与集的约束，其重访净收益仍需直接读图 |
| [Denninger 等，SPARSE](https://arxiv.org/abs/2612.45159) | 摘要 “bounds on changes in the opacity and color fields” | 剪枝与合并可从光学场变化推导界 | 颜色场界不证明重访深度或净空，本项目亦有越界实测 |

## 本文主张的取舍

1. 三维表面精度、固定写入预算上的速度和外观需出自同版本。对端的实测只适用于本文记录的部署方式。工作站结果不能替代 NX。
2. 普通注意力和外置消元在多个对照中接近或超过联合消息，因此保留算子、推导与实验证据，撤去“首次联合求解”和“联合偏置不可替代”两种笼统说法。
3. 错误观测切换、历史记忆和支持分区的先例都与目标有关。可辨识的增量需要共享同一物理相机并控制旧面柔度后的结构增益，在未参与写入的相机上同时减少假面和保护两侧背景。现有留出和走廊没有通过。

## 2027-01-01 补查新增方法的边界

下列四条按作者原始预印本摘要核对相邻思路。用途是限制表述和设计对照，未将外部论文的数值移作本项目性能。

| 原文 | 作者已经解决的部分 | 对 SplatGain 的影响 |
|---|---|---|
| [A. Pechko 等，DomeGS](https://arxiv.org/abs/2610.37172) | 处理无界场景缺少远景时的视觉补全，让天空和地平线融入高斯渲染。 | 第 122 节的方向颜色查表本身不宜宣称新颖。联立几何与颜色时，应验证无距离观测不会虚构新的自由空间或障碍。 |
| [J. Chen 等，SignGT](https://arxiv.org/abs/2310.11025) | 根据图中节点的语义相关性生成有符号注意力。 | 有符号传递早有先例。第 130 节要检验的是由同一相机的条件响应决定的方向是否比同网络错开关系和仅取绝对值更好。 |
| [A. T. Tran 和 J. Kosecka，VarSplat](https://arxiv.org/abs/2603.09673) | 在高斯中估计外观方差并投到图像，为跟踪、子图配准与回环提供可靠性信息。 | 方向斜率只描述随视角变化的期望颜色。第 123 节无测深颜色和第 130 节的三点目标都没有给出经校准的测量方差。 |
| [L. Radl 等，StopThePop](https://arxiv.org/abs/2402.00525) | 研究单个高斯共享一个排序深度产生的视点变化伪影，设计分层重排和剔除。 | 第 73、113 节更换射线深度统计时仍保持参与表与颜色。不能把这些对照写成修正了光栅化排序，需保留运动中的视点检查。 |

客厅数据的作者条目为 [A. Handa 等，ICL-NUIM](https://www.doc.ic.ac.uk/~ahanda/VaFRIC/iclnuim.html)。同房间中重复轨迹、测深版本、分辨率与合成干预不增加物理场地数。网格坐标检查与受控相机来源见[合成检验](../../V8_ICL.md)。

## 共同相机、光学覆盖与位置修正

- [Wainwright 和 Jordan 的图模型专著](https://people.eecs.berkeley.edu/~jordan/sail/readings/wainwright-jordan-fnt.pdf)从指数族对数配分函数推导均值和协方差。第 17 节交互量属于这一一般性质在四个物理动作上的实现。协方差恒等式本身不能列作贡献。第 33 至 34 节另问在实测扰动和同一量化边界下，有多少动作足以保证不变。
- [Koo 等，Gaussian Blending](https://arxiv.org/abs/2511.15102)研究像素内空间变化的透明度分布。[Müller 等，Moment-Based 3D Gaussian Splatting](https://arxiv.org/abs/2512.11800)用密度矩处理重叠与透射。[Denninger 等，SPARSE](https://arxiv.org/abs/2612.45159)对压缩中的删点和合并建立光学误差约束。因此第 24 节只把重复通行中的单侧测量反证和物理核的更新当作待验证设计，不能自称首次修正高斯的覆盖。
- [Son 等，多视图二阶优化](https://arxiv.org/abs/2611.33698)强调跨视图覆盖和冗余。[Hu、Han 的像素平面与流先验](https://arxiv.org/abs/2612.11255)在 RGB SLAM 中结合几何、测距和相机信息。第 10 节共享源测深的消元需同单侧线索、刚性深度、不同时间戳独立比较。几何约束进入优化并不足以证明其必要性。
- [LingGS](https://arxiv.org/abs/2610.36853)将学习式几何先验与显式跟踪分开。[HistGeo-SLAM](https://arxiv.org/abs/2612.34292)区分相机更新与历史几何融合。前者使用单目预测作为虚拟观测，后者面向水下。这里的对照用真实或公开合成 RGB-D 的写入信息，使用这些先例来设计反证，并未复用对方论文报告的速度和误差。
- [办公室测试](https://www.doc.ic.ac.uk/~ahanda/VaFRIC/office_room.html)是额外的一间合成房间。授权和坐标约定见[登记](../../V9_OFFICE.md)。[同一视角的两类噪声](../../V9_OFFICE_RESULTS.md)支持诊断测距变化造成的排序反转，不能推广成真实机器人上的退化概率。
