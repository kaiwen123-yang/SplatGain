# 四段 TUM 的六个实图对照

[逐视角原始计数](../public_views.csv) · [选择及图片摘要](../examples.csv) · [计时与交付](../budget.csv) · [生成](../../../experiments/v8_examples.py) · [复核](../../../experiments/v8_examples_check.py)

图取自第 0 轮冷进程实际交付的 GOFusion 与 v8 all，均无记录到的 GPU 争用。每张图左上是参考颜色，中上和右上分别为外部、自研渲染。左下绿为自研修好、红为自研损坏，灰色深浅表示其余区域。中下与右下是同一相机对应的误差，青灰色为 10 cm 以内，橙色过近，蓝色过远，紫色漏面，浅灰色无有效参考。图像缩到 320×240 用于对照，数字从原始 640×480 像素累计。

## 极值

按每个视角的净改善除以有效深度数选择。同一视角里，改对和改错可以同时发生。

![桌面改善与反例的对照，desk2 第 15 个查询](gain.png)

desk2 第 15 个查询共有 235,624 个有效测量。外部正确 122,302，更新后 230,847，修复 109,208，损伤 663。上排颜色仍有明显模糊。桌面的大量过远测量被修正。

![窗框、天花板与过远读数，room 第 5 个查询](loss.png)

room 第 5 个查询有 207,214 个有效测量，外部正确 117,815，自研 100,849。修复 27,243，同时损伤 44,209。近面错误减少，一部分变成过远，天花板与窗框附近仍有明显问题。

## 每段的典型位置

按同一比率排序，偶数个视角取偏低的中位点。序号从 1 开始，以实际评分顺序为准。

[desk](1_desk.png) · [desk2](1_desk2.png) · [xyz](1_xyz.png) · [room](1_room.png)

图像来自 J. Sturm、N. Engelhard、F. Endres、W. Burgard、D. Cremers 的 [TUM RGB-D Benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) 与本项目对这些数据的重建。原始基准见 [2012 论文](https://cvg.cit.tum.de/_media/spezial/bib/sturm12iros.pdf)。按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 署名。作了渲染、误差标色、缩放与并列。没有使用私人走廊或受限场地图像。

## 同分辨率主版本的两张额外图版

与上面六张图的原版分开。以下图片取自[实图影片](../VIDEO.md)同一批公开输入的 deployment 第 0 轮。自研为 odds 11，两边均使用 160×120 写入。布局与颜色含义同前，缩放至每格 432×324。左上为真实观测，中上为 GOFusion，右上为自研。主论文使用这一对。[数据](../matched_plates.csv) · [出图程序](../../../experiments/v8_plate.py)

![desk2 第 15 个评测相机，有利于自研的例子](matched_surface.png)

![desk2 第 4 个评测相机，不利于自研的例子](matched_chair.png)

原期望命中率依次为 52.26% 对 96.55%、53.91% 对 41.22%。两图源自上述 J. Sturm 等人的 [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)，使用同样的 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 署名，包含缩放、实测重绘与误差标色。
