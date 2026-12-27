# 只允许颜色变化时，怎样处理同一表面上的互相抵消

[在同一批原始输入上发现的外观问题](V3AG_RESULT.md) · [CUDA 实现](../src/splatgain/native/consensus.cuh) · [独立二次式](../src/splatgain/v3am_consensus.py) · [88 个实际交付文件](../results/v3am/maps.csv)

## 对同一组已经交付的高斯作干预

固定第一轮计时的较密场，分别使用 399 个原估计相机与 418 个原始 RGB-D 自估相机。只有颜色三个字节及尾部校验允许变化。读出的中心、朝向、三轴尺度和峰值均应逐位相同，所有留出视角的深度统计必须保持不变。只用各自建图时读取的 160×120 输入和当时的相机。不能从留出图估计色调、曝光或误差。

## 从一个像素的颜色中消掉局部公共值

对一条射线，$w_i$ 是第 $i$ 个高斯在真实遮挡下的颜色合成权，$\sum_i w_i\le1$。$y$ 是扣除固定背景贡献后的传感器颜色。目标像素只约束一个加权和。沿射线两个高斯的颜色误差可以抵消，换一个视角后这种抵消就可能消失。用固定的支持量 $0\le v_i\le w_i$ 和附加系数 $\lambda\ge0$，逐颜色通道构造

$$
 L(c,\mu)=\tfrac12(w^\top c-y)^2+
 \tfrac{\lambda}2\sum_i v_i(c_i-\mu)^2 .
$$

$\mu$ 的最优值为 $v^\top c/\sum_i v_i$。分母为零时第二项按零处理。记 $V(v)=\operatorname{diag}(v)-vv^\top/\sum_i v_i$。消去公共颜色后 Hessian 为 $ww^\top+\lambda V(v)$。对每个方向 $a$，$a^\top V(v)a=\min_t\sum_i v_i(a_i-t)^2$，因此 $V(v)\preceq V(w)$。又因 $\sum_i w_i\le1$，有 $V(w)\preceq\operatorname{diag}(w)-ww^\top$。于是

$$
 ww^\top+\lambda V(v)\preceq \operatorname{diag}\!\left(w+\max(0,\lambda-1)v\right).
$$

这使得 $\lambda\le1$ 时可以沿用原来的每点对角上界。加上初值颜色精度 0.025 后逐点求解并截到 $[0,1]$。推导要求贡献次序、位置、支持量及射线集合固定。只保证该目标在理想算术和固定线性合成下的下降，不能推出量化后留出质量。

## 开发比较

[实际协议](../experiments/v3am_radiance.py)复用 SG16 原文件。原样、再做三步普通颜色拟合和三种支持各取 0.10、0.40、1.20 三个强度。all 直接用 $w$。band 按实测深度差的高斯权选 $v$，带宽为 $\min(0.20,0.035+0.012d^2)$ 米。flat 在此基础上用传感器的横竖颜色差平方和 $E$ 把 $\lambda$ 缩小为 $\lambda/(1+32E)$，边界上保留原权。主候选 flat、强度 0.40。若 SSIM 提升却损害 LPIPS 或 PSNR，单独报告权衡。没有在本组重新计时，不能把其他颜色版本的速度直接当成本组速度。

[颜色反投影](https://arxiv.org/abs/2604.17155)与[逐点外观不确定性](https://arxiv.org/abs/2603.09673)已有相关研究。本项是诊断强控制的解析子问题，不作为独立学习成果。1,024 个随机 Hessian 验证对角上界与投影步，独立梯度对照、两高斯实际 CUDA 更新、单点先验和通道封存均已检查。[测试](../tests/test_v3am_consensus.py)
