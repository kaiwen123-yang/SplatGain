# 真实地图事件的配对指标

[实现](../src/splatgain/real/metrics.py) 只读取两支预测和同一个外部参考。可以比较写入前后，也可以从同一旧地图分别执行跳过和写入，再比较相同步数后的结果。报告时记录是哪一种比较、读深度的规则、步数、相机编号、参考来源和掩码来源。只有两支其他输入、查询射线和随机状态都一致时，才可把差异解释为该次干预在固定条件下的后果。

## 调用

~~~python
import json
from splatgain.real.metrics import evaluate_view, aggregate_views

view = evaluate_view(
    old_depth, new_depth, gt_depth, old_rgb, new_rgb, gt_rgb,
    object_mask=object_mask, tol=0.10, edge_threshold=0.10, ring_px=3,
)
report = aggregate_views([view])
full = report["regions"]["full"]
serialized = json.dumps(report, ensure_ascii=False, allow_nan=False)
~~~

深度是同分辨率 H×W 光轴 Z，单位米。参考只使用有限正值，零、非有限值和负值都不计入分母。有效参考处预测必须为有限正值或表示未命中的正无穷。RGB 是相同像素网格上的 H×W×3 有限数值，范围 [0,1]，不自动裁剪、换色域、配准、填洞或缩放。物体掩码为可选的 H×W 布尔矩阵。调用者负责核验两支的时间戳、裁切、相机标定和帧身份。接口检查尺寸，不能发现帧号错配。

## 分区

| 区域 | 定义 |
|---|---|
| full | 全部像素 |
| object | 独立给定物体掩码内的像素 |
| ring | 掩码按切比雪夫距离外扩 ring_px 像素后减去掩码自身，图像边界处裁切 |
| edge | 参考深度水平或竖直相邻、两端均有效且差值严格大于 edge_threshold 的像素对，两端均计入 |
| non_edge | 有效深度区域中除去 edge 的像素 |

物体掩码由参考或预先冻结的标注确定。避免根据某个分支的误差图挑区域。默认邻环宽 3 像素，默认断层阈值 0.10 米。缺深度的一侧不会制造深度边界。边界与物体及邻环可能相交，不能把所有分区计数相加。edge 与 non_edge 的几何有效像素合计等于 full 的几何分母。RGB 在各区域单独统计，full、object 和 ring 包含深度未知的像素。

## 几何计数与分母

每个区域保留整数 4×4 矩阵 transitions。行对应旧支，列对应新支，顺序由 state_order 给出。有效参考为 $z$，容差为 $\tau$。过近表示预测小于 $z-\tau$，正确包含两个容差端点，过远表示有限预测大于 $z+\tau$，未命中另列。采用 [decision.transitions](../src/splatgain/decision.py) 同一规则。默认 $\tau=0.10$ 米，按任务预先设定。

令 $N$ 为 valid_depth，等于矩阵元素和。令 $c$ 为正确状态，$C$ 为计数矩阵。

$$
G_n=\sum_{i\ne c} C_{ic},\qquad
H_n=\sum_{j\ne c} C_{cj},\qquad
\Delta_n=G_n-H_n.
$$

- gain_count、harm_count、net_count 分别记录补回、破坏和净变化。gain、harm、net 均以 $N$ 为分母，存储比率，net 乘 100 即百分点变化。
- harm_given_correct 为 $H_n/\sum_j C_{cj}$，只衡量旧支正确时被破坏的比例。
- old、new 中的 correct_rate、near_rate、far_rate、miss_rate 均以 $N$ 为分母，正确覆盖差必须等于 net。near_rate 使用相同的固定容差，不能与其他项目按距离变化的冲突判据直接比较。
- hits 为该支在有效参考上的有限预测数，misses 为该支未命中数。mae_m 为该支 abs_sum_m 除以 hits。common_mae_m 为该支 common_abs_sum_m 除以两支均命中的 common_hits。两者都与漏失率一起读，不能靠大量拒绝来获得漂亮的条件误差。

## RGB 与聚合

每支记录三个通道平方误差总和 rgb_sse，除以 $3\times\mathrm{pixels}$ 得 rgb_mse。峰值为 1，psnr_db 为 $-10\log_{10}(\mathrm{rgb\_mse})$。零误差时数学值为正无穷，JSON 中使用 null 并设置 rgb_exact 为 true。空区域两者均为 null。

SSIM 使用标准差 1.5、尺寸 11×11 的归一化高斯核，边界镜像但不重复端像素，局部方差和协方差采用加权总体矩。逐通道计算

$$
S(x,y)=
\frac{(2\mu_x\mu_y+0.01^2)(2\sigma_{xy}+0.03^2)}
{(\mu_x^2+\mu_y^2+0.01^2)(\sigma_x^2+\sigma_y^2+0.03^2)}.
$$

对三个通道求均值后按区域中心像素汇总。窗口可以跨区域，洞边和小物体会受邻域外观影响。ssim_sum 除以区域 pixels 得 ssim。不同窗口、边界延拓或颜色空间定义的分数需分开标注。

aggregate_views 可读取单帧 JSON 或同协议下互不重叠的子汇总。逐区域相加整数矩阵、像素数及各项误差和，再重算比率、MAE、PSNR 与 SSIM。它给出像素加权结果，不能与论文常用的逐视角 PSNR 等权均值混用。不同参数、空输入列表或矩阵计数不一致会报错。调用者应在外层记录视角 ID 并去重。

- views 为输入视角总数。available_views 为有该区域定义的视角数，depth_views 为该区域至少有一条有效深度参考的视角数。多个视角都未提供掩码时，物体和邻环的 status 为 no_mask。
- 有定义但没有区域像素时为 empty_region，有区域像素但没有有效参考深度时为 no_valid_depth。其他情形为 ok。零分母返回 null，计数保留零。可计算的 RGB 不随深度缺失而作废。
- 视角间像素相关。统计区间建议以独立场景、序列或干预事件为重复单位。聚合结果本身没有提供场景级不确定性或实时性证据。

[单元测试](../tests/test_event_metrics.py) 覆盖全部 16 类转移、容差端点、无参考、全未命中、局部边界与邻环、独立窗口公式、不同分辨率的计数聚合和异常输入。在仓库根目录执行

~~~sh
python -m unittest discover -s tests -p test_event_metrics.py -v
~~~
