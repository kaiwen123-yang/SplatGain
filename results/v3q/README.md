# SplatGain v3q 实验材料

[完整对比视频](https://raw.githubusercontent.com/kaiwen123-yang/SplatGain/47debb7d63e9533cf744548f32cee273f1d2b610/results/v3q/comparison.mp4) · [现行规划](../../docs/IROS_SYSTEM.md) · [北京时间工作日志](../../logs/2026-12-21.md)

## 看片顺序

- **00:06** 起依次为 fr1/desk、desk2、room、xyz，fr2/desk、xyz 和 fr3/long office household。左上为 TUM 留出实拍，其余七格分别为 v3p 主组、v3q 条件更新、v3p 可变配额、GOFusion、直接联合优化、等参数 MLP 和 v3q 允许少写组。右上角显示当前视角的 10 cm 深度正确率。保留 305 个计划查询中的 18 个无参考位姿空位。
- **01:22** 介绍三次整圈留出。约在 **01:28、02:01、02:32** 开始各圈。每格显示一个 32×32 像素区域的正确率，青色高、红色低，有效参考少于 32 个像素时记为深蓝。左上角只显示相对 v3p 主组的差，青色改善、橙色退化，饱和界为正负 2 个百分点。1,158 个计划查询全部保留，含 6 次定位失败。私人场景仅发布区域计数及汇总，不含原始画面、深度和轨迹。
- **03:04** 为结尾说明。纠错统计相同有效参考像素从错误变正确的数量，误改统计正确变错误的数量。两项均相对 v3p 的 coupled 组。影片用学习种子 11，采用原查询相机，不混入额外重定位。视频 1600×944，12 fps，191.75 秒。播放速度不能代表处理速度。

## 总表和标识

[查看单张完整总表](comparison.png) · [算法推导、结果解释及限制](../../docs/V3Q.md) · [D57 分阶段复现脚本](../../experiments/v3q_queue.sh)

| 代号 | 比较内容 |
|---|---|
| joint、direct、mlp | 预设条件 Transformer、直接解析优化、等参数 MLP |
| coupled、adaptive | v3p 的预设主组和当时追加的可变配额版 |
| go、plain | 外部 GOFusion、无策略动作的常规融合 |
| freeze、freezedirect、freezemlp | 禁用局部相机增量，保留地图编辑 |
| fullstep、blind | 不检查相机步长，或关闭学习型复核而保留测量复核 |
| additive、static、local、short | 无显式交互项、固定精度、无跨组注意力、只监督第 4 步 |
| skip、skipdirect、skipmlp | 允许未用预算和零编辑的上限组 |
| sight、sightdirect、sightmlp | 追加的主导贡献切换检查，保持严格配额 |
| veto、vetodirect、vetomlp | 追加的双帧支持检查，允许整批不写 |
| limit_ 前缀 | 旧点共同准入，策略子点和无深度颜色层一起计入 125 万点上限 |

TUM 每个场景先平均学习种子，之后按场景等权。相对常规融合的纠错与误改列使用全部有效深度像素作分母。配对表的 improvement 为正均表示左侧方法更好。上限组另报实际初写、最终保留和完全不写的窗口数。

走廊 fold=0 汇总三折有效像素，点数按折取均值。original 使用封存查询相机，local 用最近来源局部修正，guarded 定位还检查两个来源圈及较早的传感器。每次只改变读出相机，地图内容固定。主组不以其他定位下的分数替换。

## 复核入口

- [原有对照重算](references.csv) · [真实前缀](prefixes.csv) · [训练终态](models.csv) · [同权重干预](channels.csv)
- [保持位置的反事实](counterfactual.csv) · [交互分解](interaction.csv) · [相对收益](attribution.csv) · [正负步幅](direction.csv) · [步幅汇总](direction_summary.csv) · [后续同起点效果](matched.csv)
- [TUM 逐配置结果](tum.csv) · [分序列](by_scene.csv) · [场景等权](macro.csv) · [实际写入](cost.csv) · [首种子检查](first_pass.csv) · [按距离和近远错误拆分](depth.csv)
- [配对胜负、删场景及删帧](paired.csv) · [纠错与误改](pixels.csv) · [评分与地图摘要](seals.csv) · [交付数量](receipt.csv) · [字节相同的版本](identical.csv)
- [走廊完整和限点](corridor.csv) · [逐折读出变化](impact.csv) · [动作核算](decisions.csv) · [动作频率](action_counts.csv) · [位置重合](action_overlap.csv) · [宽度与不透明度互换](width_swap.csv)
- [独立里程计和闭环](loop.csv) · [时间块留出](loop_blocks.csv) · [定位检查](localization.csv) · [三套相机与同一批地图](relocalized.csv) · [共享存储核对](storage.csv)

所有计算在 D57。完整复现需原有封存输入、历史权重、走廊采集和服务器 CUDA 环境。私有观测、位置、模型和可继续更新的地图留在服务器。影片的 TUM 临时输入可用 [v3q_frames](../../experiments/v3q_frames.py) 从末图重建。

## 公开图像署名

TUM 图片来自 [TUM RGB-D SLAM Dataset and Benchmark](https://www.cvg.cit.tum.de/data/datasets/rgbd-dataset)。Jürgen Sturm、Nikolas Engelhard、Felix Endres、Wolfram Burgard、Daniel Cremers，[A Benchmark for the Evaluation of RGB-D SLAM Systems](https://www.cvg.cit.tum.de/_media/spezial/bib/sturm12iros.pdf)，IROS 2012，[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)。照片按比例缩放并与地图读出、方法名称及统计共同排版。
