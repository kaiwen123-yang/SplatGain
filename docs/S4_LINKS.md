# 漏面损害的长尾和输出尺度

[主比较](S4_RISK.md)后增加的探索。对相同的局部版和有向版只改变输出连接。保留 64 步、物理事件掩码、信息、种子和决策阈值。共新增 72 次小拟合，含控制的 28 路原尺寸回放。[选择](../results/s4/links.json) · [风险校准](../results/s4/links_calibration.json) · [实际分数](../results/s4/links_scores.json)

对每个非负观测量，均值对数损失对输出前激活 $s$ 的导数为 $(1-y/\mu)\mu'(s)$。Softplus 在大正值处导数趋于 1，指数连接在未裁剪区间的损失梯度为 $\mu-y$。增加以下对照。

1. 指数连接 $\exp(\operatorname{clip}(s,-15,7))$，限制溢出。
2. 缩放连接 $16\operatorname{softplus}(s-\log16)$，负侧近似指数函数，正侧可更快增大。
3. 分别预测修复和破坏的总量及条件占比。对一类总量 $m$，令 $\mu_j=m\pi_j$，$\pi$ 只在允许的物理事件上做 softmax。$\sum_j(\mu_j-y_j\log\mu_j)=m-(\sum_j y_j)\log m-\sum_j y_j\log\pi_j$。总量进入动作净值，条件分布提供辅助监督。共享主干使占比误差仍影响总量学习。

| 有向模型 | 预测正确转漏面总量 | 所有可选动作净值绝对误差和 | Bonn | 桌面 | 走廊 | 厨房 |
|---|---:|---:|---:|---:|---:|---:|
| 原 Softplus | 4236 | 10994 | +2083 | +35728 | +11685 | +21107 |
| 指数 | 10000 | 10463 | −348 | +35580 | +11409 | +23187 |
| 缩放 | 8584 | 10120 | −532 | +36387 | +11665 | +23594 |
| 总量和占比 | 3801 | 10697 | +3539 | +35996 | +11063 | +21603 |

前两列对照的是留一整段的传感器风险，正确转漏面实际可信量共 9151。末四列是已封存动作相对保持在 640×480 参考上的到达前 10 cm 净增，按种子平均。缩放后总量更接近，但分布也有误差，Bonn 再次退化。总量占比版到达前 10 cm、终态 10 cm 各 12/12 为正，5 cm 到达前 11/12。到达前对同类局部模型为 6/12 胜，终态 4/12 胜。性能不足以确认结构优势。

~~~bash
python -B experiments/s4_fit.py --suite links --proxy work/s2/paired01 --graph work/s4/graph02 --label work/s4/label01 --cache work/s4/links01 --output work/s4/links.json --workers 5
python -B experiments/s4_calibration.py --source results/s4/links.json --cache work/s4/links01 --label work/s4/label01 --output work/s4/links_calibration.json
PYTHONPATH=src python3 -B experiments/s4_score.py --source results/s4/links.json --cache work/s4/linkscores01 --output work/s4/links_scores.json --workers 2
~~~
