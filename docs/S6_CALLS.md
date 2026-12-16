# 从可能修复量转向实际提案的边际增益

[实验登记](S6_PROTOCOL.md) · [条件重渲染](../experiments/s6_calls.py) · [收益网络](../src/splatgain/callvalue.py) · [训练](../experiments/s6_gate.py) · [内层统计](../results/s6/calls.json) · [模型摘要](../results/s6/gate.json)

## 哪些量可学

设 $A^0$ 是当前本地决策向量，$a_i^e$ 是额外取证并运行具体细化器后在格 $i$ 产生的提案。分别通过同一个物理尺度限制，保持其他区域为当前本地决定，计算
$$
D_{i,t}^{e}=U_t(A^0_{-i},a_i^e)-U_t(A^0),\qquad t\in\{\text{早},\text{末}\}.
$$
前次实验中假设知道最优动作的可改进上限用作对照。此处使用实际给出的两个动作。每次把对应可编辑点还原为原始出生参数后再切换这组动作，其他格的尺度、旋转、不透明度均按已冻结命令重建。前序批次也用首级历史，终态含后续首级决定。采用固定分级规则定义离线结果，25–50 mm 按单批期限。以后改为学习期限时存在策略变化。该差值是单格条件边际，不等于同时替换多个格的实际总分。

对外层 $h$、内层 $j$，局部与额外模型的训练集都是四个开发房间剔除 $h,j$ 后剩余的空间。外层会议室不在这四处内。复用 [S5 嵌套局部模型](S5_CORRECTION.md)的预测摘要，核对训练身份。四个开发空间与会议室的所有来源合计 48 条内层记录，每条记录的源房间不进入其两个模型拟合。同一记录的动作若相同，增益严格为零。不同动作在后继 1、3 张建图帧上分别测量，使用相同掩码、给定轨迹和原始、可信、共识三种口径。只用地图输入。在 11646 个存在差异的格、观测与时钟组合中，单区重放的局部支路与整批原决定深度全部逐像素相同。

| 内层汇总 | 不同指令 | 可信收益大于零 | 小于零 | 净可信收益 |
|---|---:|---:|---:|---:|
| 注意力，到达前 | 3165 | 311 | 346 | −128.5 |
| MLP，到达前 | 3134 | 324 | 327 | −87.9 |
| 注意力，终态 | 1981 | 24 | 29 | 约 +1.2 |
| MLP，终态 | 1940 | 22 | 28 | 约 +0.3 |

终态很多动作已经过期。剩下的操作也可能没有改变任何首表面。将不同指令一律当成有价值的调用会系统性高估收益。统计包含复用真实房间的不同交叉折与种子，不能作为独立样本数。

## 非负分解与计算代价

调用前只能使用基础观测和分数、动作、分差和几何半径。网络分别估计 $D^+$ 和 $D^-$ 的条件均值，最终取早末平均的差。每套训练折拟合线性代价 $\hat C(K)=bN/10000+cK$，$N$ 是当前点数，$K>0$ 是调用格数，零调用成本设零。折内用[稀疏探针](S6_PROBE.md)全格和四分之一的实测时间拟合，系数逐项截为非负。这里只近似额外几何提取的用时，不把估计值充当部署测量。

$$
K^*=\arg\max_{0\le K\le\lceil|\mathcal A|/4\rceil,\ \hat C(K)\le18}
\left[\sum_{i=1}^{K}\widehat D_{(i)}-0.025\hat C(K)\right].
$$

其中候选按预测收益降序排列。18 ms 是探索性额外用时预算，价格为每毫秒 0.025 个加权正确像素，二者均在第一次门控试验时选定，未登记为设备硬件上限。该近似假定收益可加且边际代价相同，因而只需枚举排序前缀。三种子、五折、可信、原始、共识和两种投票同意才用共四种训练方式，60 次小拟合。

**第一次门控退化为零调用。** [原始决定](../results/s6/decisions.json)在四段 4557 个位置上没有给注意力分配一次取证。此结果不足以比较两种细化结构。因此在独立评分前另存[扩展对照](../results/s6/extra.json)，不覆盖初始选择。固定四分之一为 1152 次，实际改变 138 个命令。同量随机改变 251 个。去价格仍限制预测为正与估计时间上限，597 次中 102 次改变动作。降价到 0.0025 后 292 次中 21 次改变动作。

~~~bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -B experiments/s6_calls.py --inputs work/s5/input01 --probe work/s6/probe01 --oof work/s5/oof01 --folder work/s6/call01 --output work/s6/calls.json
python3 -B experiments/s6_gate.py --inputs work/s5/input01 --probe work/s6/probe01 --oof work/s5/oof01 --calls work/s6/call01 --folder work/s6/gate01 --output work/s6/gate.json
models="--local work/s5/local01 --upper work/s5/gate01 --gate work/s6/gate01 --value work/s6/value01 --experts work/s6/experts01"
python3 -B experiments/s6_decisions.py --inputs work/s5/input01 --probe work/s6/probe01 $models --folder work/s6/forecasts01 --output work/s6/decisions.json
python3 -B experiments/s6_decisions.py --extra --inputs work/s5/input01 --probe work/s6/probe01 $models --folder work/s6/forecasts02 --output work/s6/extra.json
~~~

使用冻结清单核对每步缓存。运行需要与 S5 相同的本地权重和输入，使用新输出目录。
