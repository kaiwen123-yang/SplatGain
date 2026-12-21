# SplatGain v3s 实验材料

[实验报告](../../docs/V3S.md) · [高清总表](comparison.png) · [研究规划](../../docs/IROS_SYSTEM.md) · [三折主表](corridor.csv) · [位置与动作的时距对照](assignment_test.csv) · [闭环](seam.csv) · [对比影片](https://raw.githubusercontent.com/kaiwen123-yang/SplatGain/45bc569a6996141e6cc8bf621819f19a5475d61a/results/v3s/comparison.mp4)

公开影片在 D57 编码，1600 × 944，12 fps，3 分 11.75 秒。图中青色为纠正，橙色为误改，两者均用相同的有效参考深度。第一个对照仅改变更新器，第二个对照还更换模型架构。片中学习组采用种子 11。表格使用三种子均值，走廊固定种子 11。片中速度不能反推帧率。

- 00:06 起为 TUM RGB-D。上排是留出实拍、v3r、v3s 和 GOFusion，下排给出直接法、同参 MLP 和两个像素差分。TUM RGB-D 由 J. Sturm 等提供，见 [IROS 2012 数据集](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) 和 [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)。影片对图像做了缩放、对照排版、纠错及误改标注。
- 01:22.25 起切换到走廊，约 01:29、02:02、02:33 分别出现三折。上排四个完整自研场，下排为独立外部对照和三个限点场。每个色块汇总 32 × 32 像素，不提供原始私人实拍、深度或相机。不同折来自同一开发路段。
- 03:05.75 起为说明。第 4 步和第 8 步属于同历史干预。空图持续运行的末图和一次干预不能混合计分。

[历史文件索引](inventory.csv) 与 [历史影片解码](films.csv) 截止 28ff380。[补齐曲线](curves/index.csv) 只含 v3k 邻近归因、v3q 与 v3s 数值记录，其他 201 条保留在[既有 Release](https://github.com/kaiwen123-yang/SplatGain/releases/tag/d57-history-20261221)。

主组为 relation，pool 为同参汇聚 MLP，plain 为移除显式关系，local 为去跨组注意力，shuffle 为关系错位，short 为仅第四步监督。fusion 指无策略的普通融合，anchor 指 v3s 重放的 DDD。ttt、ddd、mmm 为 v3r 同一解算器的 Transformer、直接法和 MLP。joint 代表 v3q。直接法只运行一次。

[TUM 宏平均](macro.csv) · [逐场景](scene.csv) · [配对检查](paired.csv) · [边缘拆分](edge_summary.csv) · [资源文件量](map_bytes.csv) · [训练凭证](models.csv) · [tmux 复现入口](../../experiments/v3s_queue.sh) · [起点与时距](forks.csv)

视频 SHA-256 为 `587e4e0a12f3603b8a27e107929e13164438dff7550b6b565c1969000b4cb58a`。七段计分和三折查询按各自协议保留全部失败状态。统计表不提供私有原始采集，也不意味着仅用公开仓库即可重现个人场地。
