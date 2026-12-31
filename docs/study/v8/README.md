# SplatGain　IROS 研究工作稿与方法附录

[科研验收原文](../../IROS_SYSTEM.md#research-tests) · [科学审查](../../V9_REVIEW.md) · [文献与引用边界](SOURCES.md) · [离线复查](../../../results/v8/index.html) · [全部录像](../../V9_OFFICE_RESULTS.md)

## 已验证的工作稿

[6 页双栏 PDF](https://github.com/kaiwen123-yang/SplatGain/releases/download/iros-v8-study-20270101/SplatGain-IROS-v8-paper.pdf) · [38 页方法与证据 PDF](https://github.com/kaiwen123-yang/SplatGain/releases/download/iros-v8-study-20270101/SplatGain-IROS-v8-study.pdf) · [版本和许可说明](https://github.com/kaiwen123-yang/SplatGain/releases/tag/iros-v8-study-20270101)

[源文件](https://github.com/kaiwen123-yang/SplatGain/tree/a36d21e840152cd5473aae39c2f6f4dfdc58e487/docs/study/v8)与[原始证据](https://github.com/kaiwen123-yang/SplatGain/tree/434d90330f930f36904c8ef5d4e6a442a16afd2a/results)分开固定。两个附件在发布前后各全量回读一次。根据下载内容核对 SHA-256。原始训练和查询数据不在 PDF 中。

| 文件 | 字节 | SHA-256 |
|---|---:|---|
| SplatGain-IROS-v8-paper.pdf | 2176742 | `885257d9a8f265ff60a2e44deb92c388d49beb14c8e8fe6d99ac91f27ca819bc` |
| SplatGain-IROS-v8-study.pdf | 3366492 | `4290012b1dc7a9d439874516fc300401ab1a1a6043af6a7b7352be5fc6140427` |

短稿第 6 页与长稿第 36–37 页讨论了同批总耗时、独立启动、逐段交图、预读与去掉单段的影响。读者可从页尾直接打开对应证据。请保留开发对照、合成新房间与单板实测的区别。

## 从哪里开始

**短稿**　[Which RGB-D Gaussian Map Updates Survive a Change of View?](brief.typ) 是六页双栏工作稿，供讨论问题、方法、系统和反例。表 I 和 III 使用同一批工作站进程交付的地图。图 1 与表 II 明确保留较早的常色模型。文末另有新合成房间和独立录像的检验。

**长稿（38 页）**　[Camera and surface competition in RGB-D Gaussian mapping](manuscript.typ) 给出前期基线、保护前后、相机与新点归属、离散消元、稳定性、噪声反转和各次代价。早期图表对应当时的程序与评价口径。读后续复测时不要给较早系统换时钟。该稿与短稿共用计算表。

两份均为内部研究稿，未采用正式会议模板，未提交。作者、机构、经费和匿名版尚未定稿。完整系统的工作站结果不能证明同板端到端性能。还没有足以证明条件学习交互优于所有匹配控制的证据。真实重访只有一个走廊场地，未证明物理通行能力。

| 研究问题 | 长稿页码 | 推荐对照 |
|---|---|---|
| 相机、旧面与新结构怎样分担一条射线 | 2–3、14–15、27–29、34 | 原始求解、同相机形状修正、停止偏置、普通注意力、池化和等激活解析版 |
| 哪些地图的加速与几何结果能放在一行 | 4、11–13、16–17、24–25、35–37 | 工作量、显存、原始与分段读法、同文件的可见表面、独立录像校验 |
| 为什么加入噪声后看不清细节 | 18–20、26、29–33 | 同一套相机换测深、已知与自主相机、减弱已有高斯与重排深度的区别 |
| 哪些证据不能外推 | 5–9、12、26、30–31、37–38 | 真实重访、额外六段、合成房间盲评、位姿时钟和独立测距真值 |

## 构建与逐项核对

建议使用包含完整 Git 历史的干净检出。图像只取已提交的公开计算图和注明许可的录像画面。印刷主表来自原始 CSV，生成图形仅需 Python 标准库。下列命令从项目根执行。

```bash
python -B -m experiments.v9_verify
python -B docs/study/v8/charts.py --check
python -B docs/study/v8/facts.py
mkdir -p work
python -B docs/study/v8/build.py --brief --output work/SplatGain-IROS-v8-paper.pdf
python -B docs/study/v8/build.py --output work/SplatGain-IROS-v8-study.pdf
python -B docs/study/v8/build.py --brief --verify work/SplatGain-IROS-v8-paper.pdf
python -B docs/study/v8/build.py --verify work/SplatGain-IROS-v8-study.pdf
```

创建输出前先确保目标目录存在。实验端使用 Python 3.12.3、Typst Python 绑定 0.15.2、PyMuPDF 绑定 2.3 和 MuPDF 1.28.7，字体为 Libertinus Serif 与 DejaVu Sans。构建时间戳固定。文件已存在且字节不同时拒绝覆盖。字体和排版引擎不同可能改变换行。验收包括标题、页尾、文本范围、链接、印刷单元格和原始图像对象。

[设计文件](design.typ)中的 frame 固定原始证据提交。PDF 内的数值证据可以直接点击。开封前提交、软件提交和论文源提交分别核对。工作稿不包含公开仓库之外的本地路径、真实走廊照片或相机坐标。
