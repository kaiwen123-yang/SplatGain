# 2026-12-26 封存稿的复核与构建

当前版见 [v8 与 v9 研究稿及复算](v8/README.md)。[12 月 28 日工作稿与数字包 B](revision/README.md)和[后台交接](../HANDOFF_20261228.md)保留各自当时截面。以下文字对应 12 月 26 日。

[现行证据入口](../IROS_SYSTEM.md) · [稿件源文件](manuscript.typ) · [样例索引](examples.csv) · [论文插图的原始影片](../../results/v3y/README.md)

[PDF](https://github.com/kaiwen123-yang/SplatGain/releases/download/iros-review-20261226/SplatGain-IROS-study-20261226.pdf) · [本轮数值 ZIP](https://github.com/kaiwen123-yang/SplatGain/releases/download/iros-review-20261226/SplatGain-v3z-v3ae-numerical-views.zip) · [独立复算与模拟审稿](../ROUND_REVIEW.md) · [附件检查记录](../V3V_HISTORY.md)

## 稿件范围

英文技术研究稿，题为 *When Does Joint Camera and Surface Editing Improve RGB-D Gaussian Maps?*，13 页。按 IROS 科学问题组织，用于研究内部审阅和复查。保留了未通过的模型对照、外部参数敏感性、轨迹缺口和未达到的目标，尚未按正式投稿模板制作，也没有投稿。在[会议信息页](https://2027.ieee-iros.org/)公布相应规则后，页数、模板和匿名方式须按目标届次核准。

- 第 1 至 3 页从同一射线的解释冲突出发，给出数学模型、可行相机和不可识别性反例。
- 第 4 至 6 页对比受控窗口与持续写入、相机和表示的影响，记录原始程序计时。
- 第 7 至 9 页分开讨论窄前景和误遮挡、实采重访、丢失轨迹、相同前缀干预和强解析对照。
- 第 10 至 12 页给出原生进程、强外部设置、来源相机与光学编辑、原始 RGB-D 系统与第二批公开序列。
- 第 13 页列出证据范围和参考文献。文献为方法定位所用，引用预印本不代表接收或证明本项目首创。

## 检查和构建

从完整工作区的仓库根执行。第一句仅使用 Python 标准库，检查显示表格每个数据单元、图一的原始数字、文献编号和证据路径。第二句需要 Python 的 typst 及 PyMuPDF，本次使用 typst 0.15.2 和 PyMuPDF 2.3，输出路径应尚不存在。PDF 中的表格链接固定到[科研结果快照](https://github.com/kaiwen123-yang/SplatGain/tree/aa9ad79d00dac6d7644cfbf79991e709913e15b2)。构建脚本同时校验实际页数、页面边界和必要的摘要内容。不同系统的字体与 Typst 版本可能造成换行变化。

~~~bash
python -B docs/study/build.py
python -B docs/study/build.py --output SplatGain-review.pdf
~~~

图一从本项目已校验的公开视频提取并裁切，保存为 [examples.jpg](examples.jpg)。涉及的真实图像来自 J. Sturm 等的 [TUM RGB-D 基准](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 标注和使用。图三取自实际写入时刻的二元表。图四取自逐场景、逐种子的配对表。私有场地只出现跨圈汇总数字。ETH3D 的输入定义见[官方说明](https://eth3d.ethz.ch/slam_documentation)。

## 独立数值路径

[数值复算程序](../../experiments/round_review.py)不导入原实验求解器和评分函数。第一句从本仓库中的明细与训练曲线复算，第二句可从三份公开 ZIP 直接解出逐视角数据，不必解压到本地目录。三份 ZIP 各下载一份放到同一目录即可，旧附件被新索引引用时才会读取相应表格。

~~~bash
python -B experiments/round_review.py
python -B experiments/round_review.py \
    --archive SplatGain-v3z-v3ae-numerical-views.zip \
    --prior v3v-v3y-tum-per-view.zip \
    --prior v3l-v3u-tum-per-view.zip
~~~

[前一份逐视角增量](https://github.com/kaiwen123-yang/SplatGain/releases/tag/d57-evidence-20261226)与[更早的公开逐视角表](https://github.com/kaiwen123-yang/SplatGain/releases/tag/d57-archive-20261224)分别按内容哈希复用。归档索引以实际交付路径为单位。重复读出不会再存储一份相同表格。相同读出不构成独立样本。

在受控设备上还可传入 --live 和实验根，对照文件、时钟和部分实际地图哈希。公开材料没有私人原始图像、完整地图、设备运行时或实际模型权重，不能仅从这些表再训练或重建全部场景。SSIM、LPIPS 的逐帧值及误差计数来自原评分，数值复算检查聚合与一致性，不是从每个像素重写一次整套物理渲染。

## 保留的边界

- 399 个已经估计的写入时刻和 418 个从原始传感器开始的时刻分开。已知相机输入阶段的倍数不能转为机器人整机、板端功耗或网络训练加速主张。
- 表 11 的全部留帧方案改变了对外观的判断。表 9 的同参数对照和表 12 的顺序解用于检验学习和联合求解的必要性。不同参数或不同表示的最佳单项不得拼成总成绩。
- 一次拐角、同一条走廊的三次留出、同一序列的随机种子都不能当作独立场地。移动物体后的最新真实表面仍缺独立真值。
