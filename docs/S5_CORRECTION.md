# 预测纠错价值，避免整格替换

[首次比较](S5_EXPERT.md)后增加的探索，未改变原主比较。所有目标均由建图观测获得，决策先固定，留出查询只用来审计。

## 嵌套划分

[交叉拟合程序](../experiments/s5_oof.py) · [训练集合与摘要](../results/s5/oof.json)

外层留出空间 $h$。对训练空间 $j$，局部建议必须来自只见过 $\mathcal D\setminus\{h,j\}$ 的模型。对四处开发房间，训练两个的组合有六种，共 18 次新小拟合。会议室外层不在开发集中，复用原来的三房模型。不同外层可共享相同权重，计 48 个独立来源记录，不计 48 次独立训练。最终外层仍用完整训练折的原冻结局部模型。内层模型的数据少于真实部署基准，属于分布差异。

## 从默认动作开始学习

[网络与损失](../src/splatgain/correction.py) · [拟合](../experiments/s5_focus.py) · [封存](../results/s5/focus.json) · [88 路评分](../results/s5/focus_scores.json)

令 $a_0$ 为局部原建议，六个非保持动作的预测由原分数加两时钟修正 $\delta_a^t$ 得到，保持分数固定 0.1。末层全零初始化，首步决策等于已有模型。将原收益与损害预测、原动作独热码作为每个动作查询的附加上下文。对未见该训练图的局部建议，学习相对偏好
$$
D_a^t=y_a^t-y_{a_0}^t,\qquad
\mathcal L=\frac{\sum_{a,t} w_a^t\,\operatorname{softplus}(-\operatorname{sign}(D_a^t)[s_a^t-s_{a_0}^t])}{\max(1,\sum w_a^t)}
+0.025\,\operatorname{mean}(\delta^2),\quad w=\min(3,\sqrt{|D|}).
$$
真实保持净值为零。等效操作不产生偏好梯度。两时钟预测均值选动作，另以至少 0.05 的额外预测收益为保守对照。训练时对组合困难、全部、冲突、随机四套位置分别拟合注意力和等参数非注意力，18146 参数，128 步，120 个模型。

| 给定位姿，均值净增 | Bonn | 桌面 | 走廊 | 厨房 |
|---|---:|---:|---:|---:|
| 原直接局部，到达前 | −11160 | +45096 | +10668 | +16486 |
| 困难位置修正，到达前 | −4253 | +35600 | +9175 | +12042 |
| 同位置 MLP，到达前 | −4478 | +33230 | +9296 | +10236 |
| 全部训练、困难位置修正，到达前 | −4128 | +39179 | +9929 | +14926 |
| 困难训练、全量推理，到达前 | +1900 | +29310 | +7128 | +7704 |
| 困难位置修正，终态 | −3157 | +20708 | +4692 | +2411 |
| 同位置 MLP，终态 | −3495 | +20177 | +4392 | +1909 |
| 困难训练、全量推理，终态 | +7999 | +21180 | +5680 | +146 |

困难训练和推理对同位置 MLP 到达前 7/12 胜、终态 9/12 胜。相对原局部则是 3/12、9/12。全量推理四段均值为正，但偏离最初的稀疏预算。不能依据全量对照选择新的主方法。自主估姿还要独立核对。

## 学习选择位置

[选择网络](../src/splatgain/opportunity.py) · [训练](../experiments/s5_gate.py) · [位置与权重](../results/s5/gate.json) · [76 路评分](../results/s5/gate_scores.json) · [覆盖审计](../results/s5/coverage.json)

给定局部信息 $X$，理想细化器能收回的上界是 $R=\max_a y_a-y_{a_0}$。另估计原决定的损失 $H=\max(0,-y_{a_0})$。用嵌套来源的局部预测训练小网络估计两时钟的 $R,H$。每次对预测均值做批内排序。仅在计算标签时另做一种保守处理，把原可信净值与四视角共识不严格同号的动作置零。两种标签 × 三种子 × 五套空间，共 30 次拟合。预测上界忽略了替换器也会出错。

| 相同 1152 个格次 | 到达前潜在差值 | 终态潜在差值 |
|---|---:|---:|
| 组合分差与冲突 | 3917 | 2572 |
| 只看冲突 | 4989 | 3233 |
| 预测可修正量 | 4836 | 2995 |
| 预测原动作损失 | 4630 | 2897 |
| 共识约束后预测可修正量 | 4781 | 2953 |

上表在封存后复用原独立单区参考。按预测可修正量选择时，交叉训练的注意力修正对同条件 MLP 到达前 6/12 胜、终态 9/12 胜。Bonn 仍为 −4974，桌面 +34234，走廊 +9759，厨房 +11460。选中高上界并不保证真实改善。下一项应检查同一个局部动作在低成本与昂贵观测下产生的实际差别。

~~~bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B experiments/s5_oof.py --inputs work/s5/input01 --label work/s4/label01 --local work/s5/local01 --folder work/s5/oof01 --output work/s5/oof.json
python3 -B experiments/s5_focus.py --inputs work/s5/input01 --teacher work/s5/labels01 --local work/s5/local01 --oof work/s5/oof01 --folder work/s5/focus01 --output work/s5/focus.json
python3 -B experiments/s5_gate.py --inputs work/s5/input01 --teacher work/s5/labels01 --local work/s5/local01 --oof work/s5/oof01 --focus work/s5/focus01 --retry work/s5/retry01 --folder work/s5/gate01 --output work/s5/gate.json
python3 -B experiments/s5_coverage.py --folder work/s5/audit02 --output work/s5/coverage.json
~~~

固定轨迹评分沿用 experiments/s4_score.py 的 --source、--cache 和 --output 三个参数。默认用仓库中已冻结的中间清单核对本机缓存，重跑时输出需用新路径。
