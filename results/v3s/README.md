# SplatGain v3s 实验材料

[研究规划](../../docs/IROS_SYSTEM.md) · [三折主表](corridor.csv) · [位置与动作的时距对照](assignment_test.csv) · [闭环](seam.csv) · [对比影片](comparison.mp4)

公开影片在 D57 编码，1600 × 944，12 fps，3 分 11.75 秒。图中青色为纠正，橙色为误改，两者均用相同的有效参考深度。第一个对照仅改变更新器，第二个对照还更换模型架构。片中学习组采用种子 11。表格使用三种子均值，走廊固定种子 11。片中速度不能反推帧率。

- 00:06 起为 TUM RGB-D。上排是留出实拍、v3r、v3s 和 GOFusion，下排给出直接法、同参 MLP 和两个像素差分。TUM RGB-D 由 J. Sturm 等提供，见 [IROS 2012 数据集](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) 和 [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)。影片对图像做了缩放、对照排版、纠错及误改标注。
- 01:22.25 起切换到走廊，约 01:29、02:02、02:33 分别出现三折。上排四个完整自研场，下排为独立外部对照和三个限点场。每个色块汇总 32 × 32 像素，不提供原始私人实拍、深度或相机。不同折来自同一开发路段。
- 03:05.75 起为说明。第 4 步和第 8 步属于同历史干预。空图持续运行的末图和一次干预不能混合计分。

[历史文件索引](inventory.csv) 与 [历史影片解码](films.csv) 截止 28ff380。[补齐曲线](curves/index.csv) 只含 v3k 邻近归因、v3q 与 v3s 数值记录，其他 201 条保留在[既有 Release](https://github.com/kaiwen123-yang/SplatGain/releases/tag/d57-history-20261221)。
