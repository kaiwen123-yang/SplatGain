# TUM 关键帧窗口与新增高斯的影响

[返回 v3 规划](IROS_SYSTEM.md) · [原评测口径](V3_VALIDATION.md) · [实验结果](../results/v3/opt/)

## 给定位姿下，旧点更新和后续出生分别改变了什么

按原始时间配对规则，每 40 对留出第 40 对，在 0、8、16 等帧用原相位步长 4、后续新增上限 3072 融合。fr1/desk 72 次写入、14 查询，fr1/xyz 99 次写入、19 查询，均为开发集。每次写入记录出生索引、首次再匹配和最后匹配。未复见只能说明没有再次匹配。所有写入封存后，才读取留出视角并按首帧参考系用 640×480 原生 Tiled 渲染。两段 66 个到达前和末图读数逐图复核，CUDA 与[已存 CPU](../results/v3/tum/) 的点数、2/5/10 cm、过近、漏面、边缘 2 cm 一致。

固定同一次建图产生的所有高斯身份。A 为到达前地图，U 只将当时已有点替换为末图参数，B 在 A 上拼入全部后来出生的点及其末图参数，UB 即完整末图。W75、W50 保持 UB 的点数、位置、颜色、朝向、不透明度与法向宽度，仅将切向标准差乘以 0.75、0.50。比较的是同一估计轨迹上的读出干预，若在线拒绝这些新增，后续匹配与出生会改变。

| 序列与干预 | 2 cm 正确 % | 5 cm 正确 % | 10 cm 正确 % | 过近 % | 过远 % | 漏面 % | 命中 L1 cm | 全图 PSNR dB | 边缘 2 cm % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| desk A | 52.38 | 70.69 | 81.36 | 10.16 | 1.46 | 7.02 | 6.46 | 12.87 | 16.15 |
| desk U | 54.22 | 70.86 | 81.17 | 10.05 | 1.49 | 7.29 | 6.39 | 12.87 | 16.55 |
| desk B | 45.25 | 68.56 | 83.89 | 15.30 | 0.57 | 0.24 | 8.22 | 14.47 | 16.34 |
| desk UB | 46.28 | 68.97 | 84.04 | 15.14 | 0.58 | 0.24 | 8.16 | 14.51 | 16.76 |
| desk W75 | 53.91 | 74.18 | 86.17 | 12.15 | 1.04 | 0.65 | 7.08 | 14.79 | 18.76 |
| desk W50 | 51.24 | 69.12 | 79.15 | 7.65 | 5.45 | 7.75 | 8.35 | 12.83 | 17.09 |
| xyz A | 61.81 | 76.56 | 83.94 | 12.79 | 0.71 | 2.57 | 6.67 | 16.42 | 21.90 |
| xyz U | 65.05 | 77.56 | 84.45 | 12.36 | 0.60 | 2.60 | 6.46 | 16.43 | 24.22 |
| xyz B | 63.35 | 77.27 | 84.94 | 14.79 | 0.06 | 0.21 | 7.13 | 17.09 | 24.44 |
| xyz UB | 65.58 | 77.95 | 85.24 | 14.49 | 0.06 | 0.21 | 6.99 | 17.08 | 26.10 |
| xyz W75 | 69.20 | 80.20 | 86.75 | 12.56 | 0.13 | 0.57 | 6.21 | 16.82 | 28.80 |
| xyz W50 | 62.93 | 75.02 | 81.46 | 8.34 | 2.78 | 7.42 | 6.27 | 13.25 | 28.23 |

**读出为何会偏近。** 对任一射线，深度不超过 z 的累积不透明度为 $1-\prod_{i:z_i\le z}(1-\alpha_i)$。原渲染器取该量首次达到 0.5 的位置。只要旧点参数固定，拼入任何新点都只会让首次穿越提前或不变，也可使原来的未命中变成命中。已有过近不可能靠单纯追加修复。颜色按透射率混合，多个相近投影层可以分摊颜色权重，但这个排序性质本身不足以证明具体重影的来源。

[desk](../results/v3/opt/desk_supplied_factor_summary.csv) 中 B 新增 164633 条过近，消除 0 条。按 2 cm 有 157253 条修复、385841 条破坏。U 分别修复 172104、破坏 112873，旧点更新抵消了一部分损失。相同点数下，适度收窄足迹缓解过近，过度收窄引入大量未命中。[xyz](../results/v3/opt/xyz_supplied_factor_summary.csv) 也新增 88509 条过近且消除 0 条，但 2 cm 修复 167861、破坏 99977，净值为正，W75 反而损失全图颜色。故出生应按所覆盖的层、观测支持和漏面成本判断。两段共享办公室，不能把另一段当作独立确认。

### 复算

从仓库根目录执行，TUM 指向原站归档的解压目录，输出使用未占用的本地工作目录。设备为 D54 上的 RTX PRO 6000 Blackwell Server Edition，CPU 建图、CUDA Tiled 读出。原始影像、地图和高斯身份侧表不入库。

~~~bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for seq in desk xyz; do
    python -B experiments/v3_map_seed.py "$TUM/rgbd_dataset_freiburg1_$seq" \
        --folder "work/opt/${seq}_supplied" --factor --device cuda
done
python -B -m unittest discover -s tests -p test_v3_map_seed.py -v
~~~

明细见 [desk](../results/v3/opt/desk_supplied_factor.csv) 和 [xyz](../results/v3/opt/xyz_supplied_factor.csv)。相对于各查询 A 统计修复、破坏、新增过近和消除过近，正确率及过近、过远、漏面以全部参考有效射线为分母，2 cm 统计含恰好 2 cm 的点。命中 L1 只在双方有效处计算，颜色 PSNR 取全部像素汇总的平方误差。边缘以参考深度 10 cm 跳变为准。

## 末图关键帧优化与结构消融

[程序](../experiments/v3_map_fit.py) · [优化器](../src/splatgain/v3_map.py) · [编辑](../src/splatgain/v3_map_edits.py) · [逐视角](../results/v3/opt/refit_scores.csv) · [合并表](../results/v3/opt/refit_summary.csv) · [每张快照](../results/v3/opt/refit_steps.csv)

固定同一条轨迹与同一份融合末图。在已到达的关键帧中，将最近五分之一、其余视角中相机平移较远的一半、剩余历史高有效深度视角分为三组。每步各取一张，轮流遍历。640×480 RGB 和已注册深度均为原始观测。查询从未参加优化，输出封存后才取查询相机。各臂用 PyTorch Adam，颜色、透明度 logit、四元数、各向异性对数标准差、三维中心的步长分别为 0.025、0.08、0.0125、0.035、0.00075。四元数每步单位化，中心沿各坐标的总变化限制在 ±12 mm，对数尺度变化限制在初始值的 [−0.80,+0.55]。所有分支都从克隆的 D0 重新出发。K 表示实际迭代次数，投影、排序、合成和参数梯度逐步重算。

| 代号 | 释放的变量与约束 |
|---|---|
| D0 | SeedMap 融合，未优化 |
| D1 | 颜色，RGB Charbonnier 和 5×5 盒式 SSIM，权重 0.8 与 0.2 |
| D2 | 加透明度，约束有效深度像素覆盖和旧点透明度变化 |
| D3 | 加四元数和三轴对数尺度，对形状变化加二次惩罚 |
| D4 | 加中心、鲁棒期望深度残差、同一实测面上相邻深度差及中心位移惩罚。合成透明度不超过 0.15 时不取期望深度 |
| D5 | 在 D4 前按所有历史观测重算支持度。近似同面计支持。仅当整个 5×5 邻域都量到更远表面才计自由空间冲突。被遮挡、未见不作冲突。减弱反复冲突的点，收窄边缘足迹，加过近单侧惩罚和历史颜色约束 |
| D6 | 在 D5 前执行一次删、并、分、新的固定顺序编辑，重算可见性。仅强冲突点可删。4 mm 体素内合并朝向和颜色相近的一对。按边缘支持筛选可分裂点，沿第一主轴对称拆分，从漏面或测到更近表面的传感器射线反投影新增。增加的点数受回收槽位和 3072 双重限制 |
| D7 | 与 D6 使用相同编辑和全图初始化，只让最近五帧视锥内的点接受 Adam 更新。其他点仍参与遮挡、合成和可见性初始化。未实现剔除非活跃高斯的专用核 |

D6nobirth、D6nosplit、D6nomerge、D6noprune 分别关掉新生、分裂、合并、删除。候选在编辑前确定。关闭回收操作后，可用槽位不足会连带约束分裂或新生。删并分后的持久身份、来源像素和父点另存数值侧表，SeedMap 本身继续使用紧凑行号。编辑成本由点数上限与实测时间控制，未学习延迟代价。未参与回传的硬表面深度仍用于全部主评测。

### 32 步配对结果

下表固定 K=32 作为同步数示例。完整的 1、2、4、8、16、32、64 步对照仅在 desk 和 xyz 给定位姿两轨覆盖 D1–D7。自主轨与 desk2 的主对照固定为 D0、D4、D5。跑满的优化过程不因中途得分停止。汇总共 15 种序列及轨迹组合、462 个检查点，2571 条去重评分。不同轨迹原本就有不同点数。只有同一条轨迹下 D0–D5 满足相同初始身份与点数。相机条件见[原协议](V3_VALIDATION.md)和[跟踪实验](../experiments/v3_track.py)。adjacent 为原相邻估计，C3 为共视估计，C6 为收到 C5 历史修订后重新融合的锚定图，C7 为加入重定位的因果轨迹。C7 没有自动继承 C6 锚修订。desk2 的原始跟踪中断照录，修复轨不覆盖原记录。

| 序列与轨迹 | D0 → D5 命中 L1 cm | PSNR dB | 2 cm % | 5 cm % | 10 cm % | 过近 % | 过远 % | 漏面 % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| desk supplied | 8.16 → 4.43 | 14.51 → 16.71 | 46.28 → 63.26 | 68.97 → 85.15 | 84.04 → 92.63 | 15.14 → 3.99 | 0.58 → 2.90 | 0.24 → 0.48 |
| desk adjacent | 9.39 → 10.87 | 12.35 → 11.47 | 26.77 → 20.73 | 59.99 → 49.32 | 79.91 → 73.54 | 15.39 → 5.73 | 3.25 → 18.28 | 1.46 → 2.45 |
| desk C3 | 9.52 → 9.07 | 12.74 → 12.05 | 25.27 → 25.61 | 59.14 → 57.63 | 79.23 → 79.82 | 16.85 → 6.65 | 2.63 → 11.41 | 1.29 → 2.12 |
| desk C6 | 9.80 → 9.22 | 12.71 → 12.08 | 24.24 → 22.67 | 57.56 → 55.27 | 78.35 → 79.14 | 17.70 → 7.18 | 2.70 → 11.66 | 1.25 → 2.01 |
| desk C7 | 10.74 → 7.39 | 13.06 → 13.40 | 21.88 → 28.93 | 52.42 → 66.79 | 77.58 → 85.25 | 20.19 → 9.22 | 1.48 → 4.25 | 0.76 → 1.28 |
| xyz supplied | 6.99 → 3.39 | 17.08 → 18.57 | 65.58 → 75.92 | 77.95 → 89.33 | 85.24 → 94.56 | 14.49 → 2.69 | 0.06 → 2.54 | 0.21 → 0.21 |
| xyz adjacent | 7.83 → 18.34 | 14.74 → 12.36 | 42.83 → 5.35 | 76.43 → 20.28 | 85.80 → 42.28 | 9.94 → 1.54 | 3.07 → 54.91 | 1.19 → 1.28 |
| xyz C3 | 7.48 → 14.13 | 14.09 → 12.19 | 48.77 → 10.19 | 77.44 → 27.79 | 86.29 → 60.28 | 9.94 → 1.65 | 2.63 → 36.77 | 1.14 → 1.30 |
| xyz C6 | 7.32 → 12.51 | 14.04 → 12.36 | 48.26 → 10.87 | 77.09 → 33.56 | 86.67 → 65.86 | 10.02 → 1.59 | 2.25 → 31.39 | 1.06 → 1.16 |
| xyz C7 | 6.51 → 5.93 | 14.31 → 14.05 | 48.55 → 41.90 | 80.19 → 76.45 | 88.08 → 90.03 | 10.02 → 2.96 | 1.31 → 6.09 | 0.60 → 0.93 |
| desk2 supplied | 12.99 → 5.82 | 14.41 → 16.95 | 38.21 → 56.88 | 56.66 → 79.60 | 72.49 → 89.45 | 26.48 → 5.09 | 0.54 → 4.33 | 0.49 → 1.13 |
| desk2 adjacent | 15.03 → 12.98 | 11.08 → 10.83 | 20.14 → 23.23 | 44.02 → 47.92 | 66.65 → 67.41 | 21.53 → 8.12 | 7.55 → 17.11 | 4.27 → 7.36 |
| desk2 C3 | 14.19 → 13.13 | 11.07 → 10.83 | 22.92 → 22.78 | 48.05 → 46.13 | 69.03 → 65.94 | 17.99 → 6.39 | 8.57 → 19.91 | 4.41 → 7.76 |
| desk2 C6 | 14.19 → 13.13 | 11.07 → 10.83 | 22.92 → 22.81 | 48.05 → 46.16 | 69.03 → 65.97 | 17.99 → 6.40 | 8.57 → 19.89 | 4.41 → 7.73 |
| desk2 C7 | 14.50 → 12.37 | 11.16 → 11.19 | 20.10 → 24.51 | 43.29 → 49.08 | 67.73 → 69.44 | 20.45 → 9.04 | 7.20 → 14.74 | 4.63 → 6.78 |

在 desk 给定轨，D1 对 2 cm 的改变严格为零，PSNR 升 1.33 dB。D2 达 49.60%，D3 反降至 43.73%，D4 回到 57.64%，D5 达 63.26%。D6 删除 7509、合并 1608、分裂 1536、新生 153，198577 点减少到 191149 点，63.29% 和 16.70 dB 与 D5 接近。禁分裂后反而达到 63.37% 和 16.72 dB。D7 仅对 70225 个活跃点施加梯度，降到 60.46% 和 16.14 dB。xyz 的 D6 比 D5 少 3677 点，2 cm 从 75.92% 到 75.84%。未见固定结构操作有稳定额外质量收益。

**局部坐标系与全局漂移。** 保持地图不变，用上一个预定写图帧 $a=i-7$ 的位姿误差离线平移和旋转查询相机，$T'_q=\hat T_a(T_a^{ref})^{-1}T_q^{ref}$。未配对的锚不换成别的帧。这个诊断含参考位姿，不能加到主成绩中。在 [xyz 相邻轨](../results/v3/opt/xyz_adjacent_alignment_summary.csv)，D0 的 2 cm 由 42.83% 降至 19.61%，D5 却由 5.35% 回到 47.17%，过远由 54.91% 回到 11.02%。[xyz C7](../results/v3/opt/xyz_C7_alignment_summary.csv) 的 D5 从 41.90% 回到 68.64%。[desk 相邻](../results/v3/opt/desk_adjacent_alignment_summary.csv) 和 [desk C7](../results/v3/opt/desk_C7_alignment_summary.csv) 分别从 20.73% 回到 48.88%、28.93% 回到 60.54%。冻结相机优化能增强局部测量一致性，但地图也会更贴合错误的世界坐标。仅靠不断增大深度损失或抑制前景，可能将过近转成过远。

## 诊断 64 步后突然出现的近面

[逐视角](../results/v3/opt/desk_supplied_projection.csv) · [不变参数的读出交换](../results/v3/opt/desk_supplied_projection_summary.csv) · [代码](../experiments/v3_map_projection.py)

在 desk 给定相机的 D5，K 从 32 增到 64 时，原 Tiled 深度命中 L1 由 4.43 cm 增至 13.52 cm。第 199、239、279 个查询最突出。第 239 个查询的中心像素，在相机前方 0.30 m 内共有 628 个高斯的投影进入 8σ 足迹，中心均在图外，最远横坐标绝对值超过 25530 像素。它们在该像素的累积不透明度从 0.399 升至 0.612，跨过硬深度阈值。

针孔投影导数里有 $-f_x x/z^2$ 和 $-f_y y/z^2$。当相机绕过某个极偏轴的点，深度接近裁剪面时，局部线性化会生成很大的椭圆。[gsplat 的训练投影实现](https://github.com/nerfstudio-project/gsplat/blob/v1.5.3/gsplat/cuda/include/Utils.cuh)在计算导数时对归一化方向限幅。为只检验这一个因素，在原 Tiled 的相机空间把该导数的方向限制在各边向外扩展宽、高 15% 的范围内。对世界系的输入轴施加等价的临时剪切，中心投影、深度、排序、原始 3D 参数与硬阈值均不变。临时轴不能写回地图。

仅改变上述读出，D5 的 K=64 在第 239 个查询消除 173916 条过近，14 个查询汇总 2 cm 从 57.68% 回到 66.48%，过近从 14.65% 到 3.31%，命中 L1 从 13.52 到 4.15 cm，PSNR 从 16.42 到 17.36 dB。相同改变在 D0 只将 2 cm 从 46.28% 改为 46.75%。这是训练与评测投影实现的交互，不能把变化全部归给优化算法。原末图表仍用原 Tiled，未替换负结果。诊断未检验其它核的截断、饱和、梯度或抗锯齿差异。

### 复跑窗口和读出交换

D54 的 CUDA Toolkit 12.8、PyTorch 2.8.0+cu128，安装独立 [gsplat 1.5.3](https://pypi.org/project/gsplat/1.5.3/) 环境，核对发行包内 Apache-2.0 许可证。仅导入现成的 CUDA 光栅化接口，未复制该项目源文件。首轮扩展构建约 213 秒。令 TRACK 指向跟踪程序生成的同序列去查询轨迹。传入 C6 已修订的最终锚和地图时不重写历史到达前结果。下例要求使用新的工作目录，或使用原封存轨迹生成的同一目录。重启按已完成的臂核对输入和输出摘要，未完整的臂保留部分文件再从 D0 复算。GPU 并发及反向原子加法会带来重跑差异，摘要用于检查同次快照与轨迹，不承诺跨运行逐比特一致。

~~~bash
python -m pip install gsplat==1.5.3
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export MAX_JOBS=2 TORCH_CUDA_ARCH_LIST=12.0   # 仅本批 Blackwell
run_map () {
    python -B experiments/v3_map_fit.py "$root" --folder "$out" "$@"
}
for seq in desk xyz desk2; do
    root="$TUM/rgbd_dataset_freiburg1_$seq"
    key="$seq"
    if [ "$seq" = desk2 ]; then key=1_desk2; fi
    for mode in supplied adjacent C3 C6 C7; do
        out=work/opt/"$seq"_"$mode"
        pose=()
        case "$mode" in
            adjacent) pose=(--track "work/base/${key}_40/track.csv") ;;
            C3|C7) pose=(--track "$TRACK/$key/$mode/track.csv") ;;
            C6) pose=(--anchors "$TRACK/$key/C6") ;;
        esac
        if [ "$seq" != desk2 ] && [ "$mode" = supplied ]; then
            run_map --arms D1 D2 D3 D4 D5 --stem fit15
        elif [ "$seq" = desk ] && [[ "$mode" = adjacent || "$mode" = C3 ]]; then
            run_map "${pose[@]}" --arms D1 D2 D3 D4 D5 --score off
        else
            run_map "${pose[@]}" --arms D4 D5 --score off
        fi
        run_map --arms D4 D5 --steps 32 --score only --stem joint
        if [[ "$seq" = desk && ( "$mode" = adjacent || "$mode" = C3 ) ]] ||
           [[ "$mode" = supplied && "$seq" != desk2 ]]; then
            variants=(D6 D7 D6nobirth D6nosplit D6nomerge D6noprune)
            run_map "${pose[@]}" --arms "${variants[@]}" --score off
            run_map --arms "${variants[@]}" --score only --steps 32 --stem edits
            if [ "$mode" = supplied ]; then
                run_map --arms D6 D7 --score only --stem fit67
            fi
        fi
        if [[ "$seq" != desk2 && ( "$mode" = adjacent || "$mode" = C7 ) ]]; then
            python -B experiments/v3_map_alignment.py "$root" "${pose[@]}" --folder "$out"
        fi
    done
done
python -B experiments/v3_map_report.py --source work/opt --output work/opt/check \
    {desk,xyz,desk2}_{supplied,adjacent,C3,C6,C7}
python -B experiments/v3_map_projection.py "$TUM/rgbd_dataset_freiburg1_desk" \
    --folder work/opt/desk_supplied
python -B -m unittest discover -s tests -p 'test_v3_map*.py' -v
~~~

## 真实前向、反向与共同截止时间

[测量程序](../experiments/v3_map_profile.py) · [120 项渲染记录](../results/v3/opt/profile_renderer.csv) · [发布时刻](../results/v3/opt/profile_deadline.csv) · [逐查询](../results/v3/opt/profile_timed.csv) · [质量](../results/v3/opt/profile_timed_summary.csv)

**均为共享服务器开发测量。** D54 同期有其它 GPU 作业，不能代替独占计时、整机时延或 NX 结果。取 desk 给定相机末图、时序中点的建图视角，从整组高斯按 ID 均匀抽取 16000、64000 和全部 198577 个点。两个实现各预热 2 遍，按轮次交换顺序，10 次测量取中位数。反向使用同一五通道上游向量，表中是前向连同一次向量雅可比乘积的耗时。

| 点数 | 原生 Tiled 前向 ms | 原生含反向 ms | gsplat 前向 ms | gsplat 含反向 ms | RGB 平均绝对差 | 颜色梯度相对 L2 差 |
|---:|---:|---:|---:|---:|---:|---:|
| 16000 | 33.34 | 78.77 | 2.31 | 3.77 | 0.00110 | 0.00605 |
| 64000 | 96.41 | 154.59 | 1.63 | 4.00 | 0.00120 | 0.01154 |
| 198577 | 227.95 | 404.83 | 2.34 | 4.37 | 0.00245 | 0.04599 |

原生 Tiled 使用 FP64、CPU 投影及分桶、CUDA 光栅、主机读回与 CPU 拉回，含反向调用仍生成硬深度与共享相机梯度。gsplat 使用 FP32 驻留 GPU，计算 RGB、深度矩与不透明度，对五组高斯参数求导。前者记录显式核缓冲字节，后者是当前进程 PyTorch 分配峰值，不能直接相减。最大规模含反向分别为 66101204 与 76067840 字节。两个实现的预处理和返回值不同，表中差异无法归于单一核函数。另有上节所示的偏轴近面差异。

以同一张 desk D0 末图，在已解码的关键帧驻留 GPU、已预热的条件下，从转换高斯与可见性建模开始计时，1、2、4、8、16、32、64 步都实际生成 CPU 端 SeedMap，逐次核对墙钟完成时刻。包括较早时刻生成快照的开销，未含磁盘落盘、后续显示、前端跟踪和解码。所有臂均跑满，若截止前没有新快照则消费者沿用 D0。以截止时最后完成的快照重新读取全部 14 个查询。此处只有一遍，共用时限下的例子不能给出稳定的性能排序。

- 1000 ms 内 D1–D7 分别交付 32、32、16、16、8、16、16 步的地图。D5 交付用 900.3 ms，2 cm 为 58.94%，命中深度 L1 为 4.90 cm，漏面为 0.44%。
- 2000 ms 时七臂均已交付 64 步。D5 的 L1 反升至 13.51 cm，D7 的 L1 为 4.87 cm。延长优化时限不能修复投影实现的差异。保留原始渲染器的计分结果。

~~~bash
python -B experiments/v3_map_profile.py "$TUM/rgbd_dataset_freiburg1_desk" \
  --map work/opt/desk_supplied/D0_k0.npz --folder work/opt/profile \
  --warmup 2 --trials 10 --repeats 1 --budgets 1000 2000
~~~

在已分配独占资源时，可加 --exclusive 并用新目录、增加重复次数。该开关检查 NVIDIA 可见的其它计算进程，发现竞争即报错，不能证明 CPU 独占或热稳态。

## 连续写回，不等到末图

[逐次写入](../results/v3/opt/live_events.csv) · [逐查询](../results/v3/opt/live_scores.csv) · [汇总](../results/v3/opt/live_summary.csv) · [代码](../experiments/v3_map_live.py)

同一份稀疏关键帧列表，每 5 个预定写图时刻和序列末尾对当前地图执行更新。保留最近至多 12 个已融合的关键帧，将窗口中央的一个历史帧排除在这一次 Adam 采样和 D5 可见性计算之外，剩余视角按同一规则采样 4 步。下一次 SeedMap 配准与出生直接读更新后的图。关键帧位姿仍按给定或传感器 C7 预先锁定，未将地图编辑传回跟踪。到达前取持有的最新写图状态，未模拟墙钟截止。四臂完整封存后才取查询。

- L0 为连续 SeedMap，L1 每次只优化颜色，L5 每次执行上述 D5。L5V 在每次提交前用留出的那个旧建图帧核验。先试完整提案，未通过再试线性插值 25% 并单位化四元数，再不通过就沿用未优化图。核验指标为 RGB 均方差与期望深度绝对误差，深度在 0.3 m 截断，未命中罚 0.3 m，两项均不得增加。此帧已参与过融合，可用于历史检查，不是独立测试。
- 表中的 arr 表示每个留出查询到达前的版本，end 表示全序列结束后的版本。修复、破坏、过近新增与消除均相对于该查询的 L0_arr。独立策略分叉后有不同的匹配、出生和点数。对照不能归为同候选、等点数或等耗时。四臂两轨两段共 1368 个预定写图时刻，528 条评分。
- 写图日记按窗口原子发布，重启时核查输入指纹、策略及上一张快照。测试在未完成的窗口内注入中断，恢复后的两个中间版本和最终版本与无中断的一致。该测试只验证恢复逻辑，不保证 CUDA 原子加法逐比特确定。

| 场景与轨迹 | 末图策略 | 点数 | PSNR dB | L1 cm | 2 cm % | 5 cm % | 10 cm % | 过近 % | 过远 % | 漏面 % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| desk supplied | L0 | 198577 | 14.51 | 8.16 | 46.28 | 68.97 | 84.04 | 15.14 | 0.58 | 0.24 |
| desk supplied | L1 | 198577 | 14.97 | 8.16 | 46.28 | 68.97 | 84.04 | 15.14 | 0.58 | 0.24 |
| desk supplied | L5 | 206475 | 15.29 | 5.03 | 61.04 | 82.68 | 90.58 | 4.04 | 4.19 | 1.19 |
| desk supplied | L5V | 202749 | 15.83 | 4.96 | 61.93 | 83.27 | 91.13 | 4.43 | 3.76 | 0.68 |
| desk C7 | L0 | 192919 | 13.06 | 10.74 | 21.88 | 52.42 | 77.58 | 20.19 | 1.48 | 0.76 |
| desk C7 | L1 | 192919 | 13.04 | 10.74 | 21.88 | 52.42 | 77.58 | 20.19 | 1.48 | 0.76 |
| desk C7 | L5 | 201872 | 13.06 | 7.43 | 30.65 | 69.45 | 84.83 | 7.99 | 5.25 | 1.92 |
| desk C7 | L5V | 198743 | 13.17 | 7.61 | 29.42 | 68.59 | 84.81 | 8.96 | 4.80 | 1.42 |
| xyz supplied | L0 | 119131 | 17.08 | 6.99 | 65.58 | 77.95 | 85.24 | 14.49 | 0.06 | 0.21 |
| xyz supplied | L1 | 119131 | 17.13 | 6.99 | 65.58 | 77.95 | 85.24 | 14.49 | 0.06 | 0.21 |
| xyz supplied | L5 | 149996 | 17.62 | 3.54 | 73.45 | 88.56 | 94.17 | 2.63 | 2.85 | 0.36 |
| xyz supplied | L5V | 137907 | 17.81 | 3.68 | 74.02 | 88.46 | 94.11 | 3.50 | 2.20 | 0.20 |
| xyz C7 | L0 | 115189 | 14.31 | 6.51 | 48.55 | 80.19 | 88.08 | 10.02 | 1.31 | 0.60 |
| xyz C7 | L1 | 115189 | 13.36 | 6.51 | 48.55 | 80.19 | 88.08 | 10.02 | 1.31 | 0.60 |
| xyz C7 | L5 | 145337 | 13.01 | 6.78 | 36.50 | 67.81 | 87.58 | 3.54 | 7.93 | 0.94 |
| xyz C7 | L5V | 136569 | 13.08 | 6.66 | 37.17 | 69.73 | 87.94 | 3.68 | 7.45 | 0.92 |

给定位姿时 L5 两段都改善末图 2 cm，但会增加点数和漏面。desk 的 C7 轨上，L5 到达前 2 cm 从 24.47% 提至 28.00%，末图从 21.88% 提至 30.65%，保留更多远层与空洞。xyz 的 C7 轨上，L5 到达前 L1 从 5.83 降至 5.40 cm，2 cm 却从 51.13% 降至 40.99%，末图 2 cm 从 48.55% 降至 36.50%，地图多了 30148 个点。L5V 在这两条 C7 轨的 15、20 个窗口分别接受 11、10 次完整更新与 1、6 次部分更新，另有 3、4 次拒绝。历史单帧核验不足以保证全局收益。

~~~bash
for seq in desk xyz; do
    root="$TUM/rgbd_dataset_freiburg1_$seq"
    python -B experiments/v3_map_live.py "$root" --folder "work/opt/live/${seq}_supplied"
    python -B experiments/v3_map_live.py "$root" --track "$TRACK/$seq/C7/track.csv" \
        --folder "work/opt/live/${seq}_C7"
done
python -B experiments/v3_map_live_report.py --source work/opt --output work/opt/live_report \
    {desk,xyz}_{supplied,C7}
~~~

## 完整办公室轨迹与共同命中审计

[补充 387 个读数](../results/v3/opt/extension/refit_scores.csv) · [轨迹对照](../results/v3/opt/extension/refit_summary.csv) · [快照](../results/v3/opt/extension/refit_steps.csv) · [重叠支持](../results/v3/opt/extension/common_summary.csv) · [逐帧分解](../results/v3/opt/extension/common.csv)

fr1/room 保留 33 个查询，共 7693217 条参考有效射线，标准融合同样每 8 对写入一次。原投影下给定位姿 D0、D4、D5 的命中 L1 分别为 18.42、34.69、17.00 cm。使用[同一限幅读出](../results/v3/opt/extension/room_supplied_projection_summary.csv)时分别为 9.41、6.43、4.98 cm，2 cm 为 48.74%、56.21%、58.51%，漏面为 2.41%、1.70%、2.62%。[自主 C7](../results/v3/opt/extension/room_C7_projection_summary.csv) 同样限幅后仍为 35.53、33.78、34.23 cm，2 cm 只有 9.00%、9.56%、8.05%。修正偏轴投影不足以修复全局位姿漂移。原生与限幅的逐帧记录分别见 [给定](../results/v3/opt/extension/room_supplied_projection.csv) 和 [C7](../results/v3/opt/extension/room_C7_projection.csv)。

desk2 失跟恢复轨 R0、R7 分别使用恢复后的相邻与 C7 轨，原始轨不覆盖。R0 的 D5 使 2 cm 从 23.24% 降至 8.45%，过远从 11.10% 增至 48.68%。R7 的 D5 使 2 cm 从 19.03% 到 21.25%，但过远从 5.75% 增至 16.33%。不能用补齐传感器帧这一项抵消地图质量退化。

### 覆盖和精度分开

在原 Tiled 上对每条查询分别取 D0 和 D5 均有有效硬深度的射线。只在这个交集上重新计算 L1。另将所有参考有效像素纳入分母，每个未命中罚 1 m。把 2 cm 正确数的总差分解成交集内变化和覆盖变化，逐帧检查与原始主表守恒。下表的覆盖净值为 D5 新命中且正确的条数减去 D0 命中且正确而 D5 未命中的条数。D5 均为末图 32 步。C7 使用首次记录的原始轨迹。

| 序列 | 轨迹 | 共同命中 % | 共同命中 L1 cm | 漏面罚 1 m 的 L1 cm | 交集净正确 2 cm | 覆盖净正确 2 cm |
|---|---|---:|---:|---:|---:|---:|
| desk | supplied | 99.44 | 8.12 → 4.43 | 8.38 → 4.89 | 548237 | -3366 |
| desk | C7 | 98.60 | 10.58 → 7.38 | 11.41 → 8.57 | 228229 | -1893 |
| xyz | supplied | 99.67 | 6.99 → 3.39 | 7.18 → 3.59 | 458585 | -1870 |
| xyz | C7 | 98.91 | 6.46 → 5.92 | 7.07 → 6.80 | -285845 | -8198 |
| desk2 | supplied | 98.65 | 12.81 → 5.83 | 13.42 → 6.89 | 652960 | -7730 |
| desk2 | C7 | 92.17 | 13.48 → 12.31 | 18.46 → 18.31 | 153796 | -1302 |
| room | supplied | 97.33 | 18.39 → 16.77 | 19.74 → 18.63 | 485921 | -18254 |
| room | C7 | 89.75 | 41.46 → 35.39 | 46.30 → 41.58 | -39758 | -3040 |

给定位姿时四条轨迹的交集内 2 cm 均增加，D5 的精细几何收益不能只用覆盖变化解释。xyz 和 room 自主 C7 的交集 L1 虽然改善，2 cm 仍分别净损 285845、39758 条，说明大误差减少与中等误差增多可以同时出现。这里只在两图的共同命中位置计算配对差，不能替代整图漏面比较。

~~~bash
for seq in room desk2; do
    root="$TUM/rgbd_dataset_freiburg1_$seq"
    if [ "$seq" = room ]; then arms=(supplied adjacent C7); else arms=(R0 R7); fi
    for arm in "${arms[@]}"; do
        out="work/opt/${seq}_$arm"
        case "$arm" in
            supplied) args=() ;;
            adjacent) args=(--track work/base/1_room_40/track.csv) ;;
            C7) args=(--track "$TRACK/1_room/C7/track.csv") ;;
            R0) args=(--track "$TRACK/recovery/1_desk2/R0/track.csv") ;;
            R7) args=(--track "$TRACK/recovery/1_desk2/C7/track.csv") ;;
        esac
        run_map "${args[@]}" --arms D4 D5 --score off
        run_map --arms D4 D5 --score only --steps 32 --stem joint
        if [[ "$arm" = supplied || "$arm" = C7 ]]; then
            python -B experiments/v3_map_projection.py "$root" --folder "$out" --names D0_k0 D4_k32 D5_k32
        fi
    done
done
python -B experiments/v3_map_report.py --source work/opt --output work/opt/extension \
  room_{supplied,adjacent,C7} desk2_{R0,R7}
python -B experiments/v3_map_support.py --root "$TUM" --source work/opt
~~~

## 按真实所有者激活子图

[程序](../experiments/v3_map_submap.py) · [逐图结果与激活记录](../results/v3/opt/submaps/)

固定 C6 已修订的锚、历史帧、物理高斯 ID 与点数。按每 8 次预定建图时刻归属子图。D7A 取最近两个非空子图，D7S 取最新一个和最近五张支持帧中被再次观测最多的较早子图。这里的票数按稳定 ID 的观测次数计算，不能把重放后非连续的逻辑 ID 当成行号。均采用 D5 的 32 步与相同视角，不执行增删。渲染整图以保留遮挡，只允许被选子图接受可见性初始化和梯度。输出之前还原非活跃行，逐项核对位级不变。它检验的是改动范围，仍然需要全图光栅化和梯度，不能直接宣称节省了计算。

| 轨迹 | D7A / D7S 活跃点 | 全图点数 | D0 / D5 / D7A / D7S 的 2 cm % | D0 / D5 / D7A / D7S 的命中 L1 cm |
|---|---:|---:|---:|---:|
| [desk](../results/v3/opt/submaps/desk_submap_summary.csv) | 36026 / 36026 | 205599 | 24.24 / 22.67 / 24.23 / 24.23 | 9.80 / 9.22 / 9.79 / 9.79 |
| [xyz](../results/v3/opt/submaps/xyz_submap_summary.csv) | 2344 / 21086 | 145698 | 48.26 / 10.87 / 48.26 / 48.45 | 7.32 / 12.51 / 7.31 / 7.20 |
| [desk2](../results/v3/opt/submaps/desk2_submap_summary.csv) | 30019 / 33691 | 178633 | 22.92 / 22.81 / 23.06 / 22.86 | 14.19 / 13.13 / 13.77 / 14.04 |
| [room](../results/v3/opt/submaps/room_submap_summary.csv) | 12637 / 25076 | 507316 | 8.84 / 6.72 / 8.84 / 8.86 | 44.49 / 48.36 / 44.45 / 44.46 |

限制可写范围保住了 xyz 的大部分细几何，仍未解决 room 的系统性漂移。desk 的 D7A 与 D7S 都选中子图 7、8，属于同一选择的两次执行。不能把这两行当作不同策略在该场景都获胜。

~~~bash
for key in desk xyz 1_desk2 1_room; do
    seq=${key#1_}
    root="$TUM/rgbd_dataset_freiburg1_$seq"
    out="work/opt/${seq}_C6"
    if [ "$seq" = room ]; then
        run_map --anchors "$TRACK/$key/C6" --arms D4 D5 --steps 32 --stem joint
    fi
    python -B experiments/v3_map_submap.py "$root" --folder "$out" --anchors "$TRACK/$key/C6"
done
~~~

按前述命令先生成 desk、xyz、desk2 的 C6 对照，子图脚本重新校验初始地图，并保留原 D5 的 32 步输出作为完整窗口对照。在每段的工作目录生成 submap.csv、submap_summary.csv、submap_policy.csv，公开版文件名前加序列名。

## 恢复轨和房间大环路的持续更新

[写图事件](../results/v3/opt/extension/live_events.csv) · [384 条评分](../results/v3/opt/extension/live_scores.csv) · [分组汇总](../results/v3/opt/extension/live_summary.csv)

按上一节连续写回实验相同的 4 步、12 关键帧、每 5 个预定写图时刻调用一次，补测 desk2 R5 和 room C7。R5 使用恢复后的 C5 轨迹文件，末图几何与已封存的恢复轨基线逐项核对。两序列四臂共 988 个预定写图时刻。除了首个对照，L1 只优化颜色，L5 更新几何和颜色，L5V 对历史帧额外核验。

| 序列与轨迹 | 策略 | 到达前 2 cm % | 末图 L1 cm | 末图 2 cm % | 末图 5 cm % | 末图 10 cm % | 过近 % | 过远 % | 漏面 % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| desk2 R5 | L0 | 22.40 | 13.40 | 25.03 | 49.27 | 71.01 | 15.25 | 11.81 | 1.93 |
| desk2 R5 | L5 | 16.88 | 23.47 | 3.70 | 10.77 | 29.30 | 3.14 | 59.75 | 7.82 |
| desk2 R5 | L5V | 17.46 | 23.65 | 3.96 | 11.26 | 30.15 | 3.24 | 59.53 | 7.08 |
| room C7 | L0 | 8.29 | 42.13 | 8.88 | 20.30 | 31.53 | 49.64 | 11.61 | 7.22 |
| room C7 | L5 | 6.52 | 51.13 | 4.98 | 12.58 | 24.12 | 49.21 | 18.26 | 8.42 |
| room C7 | L5V | 6.66 | 40.18 | 5.53 | 14.22 | 27.19 | 41.76 | 22.38 | 8.66 |

desk2 R5 的 L5 让大量过近转成过远，终态全图 PSNR 从 11.50 降至 9.77 dB。room 的 L5V 降低了命中 L1，但 2/5/10 cm 均下降，漏面增加。没有把历史单视角核验提升为默认策略。重新复核 desk 与 xyz 两种姿态共 66 张 L0 末图读数，和统一评测器对比 RGB 通道数、有效深度、边缘、2/5/10 cm、过近、过远、漏面、点数及命中 L1 分子逐项一致。统一评测先把色值转成 FP32，原始累积 SSE 最大单幅差小于 0.0001。对应的自动检查在 [test_v3_map_joint.py](../tests/test_v3_map_joint.py)。

~~~bash
python -B experiments/v3_map_live.py "$TUM/rgbd_dataset_freiburg1_desk2" \
    --track "$TRACK/recovery/1_desk2/C5/track.csv" --folder work/opt/live/desk2_R5
python -B experiments/v3_map_live.py "$TUM/rgbd_dataset_freiburg1_room" \
    --track "$TRACK/1_room/C7/track.csv" --folder work/opt/live/room_C7
python -B experiments/v3_map_live_report.py --source work/opt --output work/opt/extension \
    --recovery "$TRACK/recovery/1_desk2/C5_map" desk2_R5 room_C7
~~~

## 近裁剪面故障定位与跨序列复测

[独立窗口复跑](../experiments/v3_map_transfer.py) · [薄层贡献](../experiments/v3_map_near.py) · [输入校验](../results/v3/opt/near/prefixes.csv) · [解算记录](../results/v3/opt/near/steps.csv) · [逐图](../results/v3/opt/near/scores.csv) · [汇总](../results/v3/opt/near/summary.csv) · [传感器与偏轴诊断](../results/v3/opt/near/checks.csv)

fr3/long_office_household 为学习算子的训练空间，以下只检验投影实现与窗口优化行为。fr1/xyz 为开发对照。四份 D0 初始图都与独立基准程序校验指纹。fr3 最先能配准动捕的是第 2 对，沿用统一评测器的第一个共同传感器锚。原索引 0 的给定相机不可用，311 次计划写入中实际写入 310 次，C7 写入 311 次。自主状态生成和优化完全不读参考位姿。给定位姿对照和离线评分分别有权使用独立轨迹。每种状态都用同一张图读出原始与限幅两种投影。D4、D5 只在末图做 32 步，每步 3 个视角，共见 96 个不同视角。D5 初始可见性另查全部历史。

**异常在读取地图时就能产生。** 62 个 fr3 查询共 15863132 条有效参考射线。两种相机和三种地图在原 Tiled 下全部为过近，2、5、10 cm 均为 0%。逐张核查原始深度除以 5000 后的参考，最小有效深度仍有 0.484 m。每个查询用图像中心像素 (320,240) 取证。只看相机光轴深度在 (0.05,0.06] m 的高斯，给定相机 D0 每次都有 59 至 589 个画面外高斯触及中心，累积不透明度最低 0.8305。六种设置合计 372 次读出，薄层贡献者的中心均在画面外，每次累积不透明度都已超过 0.5。这个薄层就足以给中心像素制造近裁剪面的假表面。中心像素用于解释机制，整图结论另外用所有有效射线测得。

**仅限幅导数后，在相同渲染器下逐项比较。** 中心像素在 0.30 m 内的累积不透明度在上述 372 次读出中全部降为 0。下面只列限幅值，未与原值择优混用。

| fr3 条件 | PSNR dB | 命中 L1 cm | 2 cm % | 5 cm % | 10 cm % | 过近 % | 过远 % | 漏面 % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 给定 D0 | 15.49 | 16.53 | 37.56 | 60.04 | 75.04 | 24.76 | 0.10 | 0.09 |
| 给定 D4 | 16.26 | 8.45 | 55.16 | 77.12 | 86.54 | 11.96 | 1.43 | 0.08 |
| 给定 D5 | 16.53 | 6.60 | 58.83 | 81.29 | 89.64 | 6.92 | 3.31 | 0.13 |
| C7 D0 | 13.89 | 23.94 | 17.76 | 36.95 | 55.86 | 42.96 | 1.02 | 0.15 |
| C7 D4 | 14.58 | 14.51 | 33.85 | 57.20 | 71.97 | 25.28 | 2.61 | 0.14 |
| C7 D5 | 14.78 | 12.10 | 37.43 | 63.29 | 77.63 | 17.48 | 4.63 | 0.26 |

在 fr1/xyz 上进行相同复核，19 个查询两轨三种地图的中心像素在 0.30 m 内均无贡献。原始与限幅读出逐图 2 cm 正确数不变。原始重放用线性求解，跨序列程序按基准接口显式应用坐标变换，两者单幅颜色 SSE 最大差小于 10⁻⁹。C7 的 D5 退化不能用 fr3 发现的视场外足迹解释。每次比较仍须同时报告过远与漏面。

### 复现

复用前述 fr1/xyz 轨迹和工作目录。工作目录每组都要保留初始图、32 步快照与解算表，BENCH 为独立基准快照根目录。每进程 PyTorch 最大分配比 0.095 仅用于共享 D54。fr3 首次执行完两组程序后，因运行中编辑临时外壳脚本导致 Bash 收尾解析失败。已保留当时日志，重新校验脚本语法、两轨每张快照摘要、全部查询和独立基准图，数据齐全。

~~~bash
for key in 3_long_office_household xyz; do
    root="$TUM/rgbd_dataset_freiburg$key"
    if [ "$key" = xyz ]; then root="$TUM/rgbd_dataset_freiburg1_xyz"; fi
    for arm in supplied C7; do
        flags=()
        if [ "$arm" = C7 ]; then flags=(--track "$TRACK/$key/C7/track.csv"); fi
        out="work/opt/${key}_$arm"
        if [ "$key" != xyz ]; then
            python -B experiments/v3_map_transfer.py "$root" --folder "$out" --gpu-fraction .095 "${flags[@]}"
        fi
        python -B experiments/v3_map_near.py "$root" --folder "$out" "${flags[@]}"
    done
done
python -B experiments/v3_map_near_report.py --source work/opt --benchmark "$BENCH" \
    --output work/opt/near {3_long_office_household,xyz}_{supplied,C7}
~~~

## fr2/xyz 复核

[首图与锚](../results/v3/opt/fr2_near/prefixes.csv) · [快照](../results/v3/opt/fr2_near/steps.csv) · [2160 个读数](../results/v3/opt/fr2_near/scores.csv) · [轨迹汇总](../results/v3/opt/fr2_near/summary.csv) · [薄层检查](../results/v3/opt/fr2_near/checks.csv)

fr2/xyz 归入训练空间。排除原始动捕中八个歧义时间戳，仅对给定位姿和离线查询相机使用该参考。保留 3615 对传感器输入，452 张预定建图关键帧，90 个查询，共 19260214 条参考有效射线。每份初始图均重算一次。给定、C0 相邻、C5 局部 BA 和 C7 重定位分别保留各自的点数。三个优化阶段和两种投影交叉后，原生与限幅的几何计数在 1080 个配对中逐图一致。虽然有个别高斯中心位于近裁剪面附近，0.30 m 内没有一个高斯的投影足迹触及中心像素。参考深度最小值约 0.4884 m。此序列没有复现 fr3 的中心遮挡故障。

| 轨迹 | 点数 | D0 → D5 的 L1 cm | PSNR dB | 2 cm % | 5 cm % | 10 cm % | 过近 % | 过远 % | 漏面 % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 给定 | 148678 | 9.21 → 4.13 | 14.00 → 14.55 | 62.48 → 73.48 | 77.14 → 89.98 | 84.12 → 95.00 | 15.84 → 2.98 | 0.01 → 1.97 | 0.03 → 0.05 |
| C0 | 148547 | 10.31 → 7.26 | 13.61 → 13.03 | 36.47 → 48.24 | 73.54 → 81.59 | 84.32 → 90.36 | 15.43 → 5.68 | 0.20 → 3.67 | 0.05 → 0.28 |
| C5 | 140268 | 8.07 → 5.37 | 13.81 → 13.70 | 52.06 → 61.53 | 78.40 → 86.92 | 86.19 → 93.57 | 13.48 → 3.45 | 0.28 → 2.88 | 0.04 → 0.10 |
| C7 | 139973 | 7.77 → 4.91 | 13.93 → 13.97 | 52.21 → 62.49 | 78.40 → 87.19 | 86.80 → 93.72 | 12.98 → 3.17 | 0.19 → 3.02 | 0.04 → 0.10 |

C7 自主轨 D4 也达到 62.18%、4.93 cm 和 14.00 dB。遮挡项之外，已经有相当部分来自 D4 的几何优化。D5 在 C0、C5 上损失了颜色，各轨的过远与漏面都有增加。在本序列的改善还不能推断另一物理空间的表现。

~~~bash
root="$TUM/rgbd_dataset_freiburg2_xyz"
for arm in supplied C0 C5 C7; do
    flags=()
    case "$arm" in
        C0) flags=(--track work/base/2_xyz_40/track.csv) ;;
        C5|C7) flags=(--track "$TRACK/2_xyz/$arm/track.csv") ;;
    esac
    out="work/opt/2_xyz_$arm"
    python -B experiments/v3_map_transfer.py "$root" --folder "$out" --gpu-fraction .095 "${flags[@]}"
    python -B experiments/v3_map_near.py "$root" --folder "$out" "${flags[@]}"
done
python -B experiments/v3_map_near_report.py --source work/opt --benchmark "$BENCH" \
    --output work/opt/fr2_near 2_xyz_{supplied,C0,C5,C7}
~~~

## 自主持续写图后的 RGB、结构与感知指标

将 desk2 R5、room C7 的 L0、L5、L5V 末图直接交给统一评测器。固定相机、地图和查询，再交换原始与限幅投影。[12 组结果](../results/v3/opt/livebench/summary.csv)和 [288 条逐视角记录](../results/v3/opt/livebench/views.csv)使用全图 RGB、11×11 高斯核 SSIM 与 LPIPS SqueezeNet v0.1。此处 SSIM 与优化时采用的 5×5 盒式损失不同。读出时长为并发开发记录。原始投影的硬深度正确数和命中 L1 分子已与原时间序列的末图读数逐项核对。

| 限幅后 | PSNR dB | SSIM | LPIPS | 命中 L1 cm | 含漏面惩罚 L1 cm | 2 cm % | 漏面 % |
|---|---:|---:|---:|---:|---:|---:|---:|
| desk2 R5 L0 | 11.49 | 0.366 | 0.487 | 13.40 | 15.07 | 25.00 | 1.94 |
| desk2 R5 L5 | 9.70 | 0.336 | 0.536 | 23.53 | 29.73 | 3.67 | 8.11 |
| desk2 R5 L5V | 9.79 | 0.332 | 0.537 | 23.70 | 29.22 | 3.92 | 7.23 |
| room C7 L0 | 9.19 | 0.312 | 0.570 | 35.53 | 40.71 | 9.00 | 8.04 |
| room C7 L5 | 8.80 | 0.311 | 0.600 | 35.39 | 42.67 | 5.45 | 11.27 |
| room C7 L5V | 8.90 | 0.312 | 0.595 | 35.24 | 42.05 | 5.51 | 10.51 |

修正偏轴投影后，desk2 R5 仍有接近 60% 的过远误差。room C7 仅看命中 L1 会略有改善，计入漏面后两种持续更新都更差，LPIPS 均上升。这两条自主轨不支持把持续 D5 设置为默认策略。

~~~bash
bash experiments/v3_map_live_bench.sh "$TUM" "$TRACK" work/opt/live work/opt/livebench
~~~

## fr2/xyz 持续更新与同点数末图诊断

[在线写入](../results/v3/opt/fr2_live/live_events.csv) · [逐查询](../results/v3/opt/fr2_live/live_scores.csv) · [合并](../results/v3/opt/fr2_live/live_summary.csv) · [冻结后同点数干预](../experiments/v3_map_count.py)

固定 fr2/xyz 的 C7 传感器轨迹，重放 452 个预定时刻，每 5 次写图和最后一个时刻执行至多 4 步 Adam。四种策略各有 91 次窗口机会，共 1808 个写图时刻、720 条评分。相机不随地图策略变化。当前地图的改变会影响后续匹配和出生，因此点数可以不同。此序列归训练空间，不能用来证实跨场景学习效果。

| 时点和策略 | 平均点数 | PSNR dB | L1 cm | 2 cm % | 5 cm % | 10 cm % | 过近 % | 过远 % | 漏面 % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 到达前 L0 | 91898 | 13.25 | 6.21 | 67.67 | 83.89 | 89.34 | 9.86 | 0.57 | 0.23 |
| 到达前 L5 | 129584 | 16.68 | 4.19 | 71.57 | 89.57 | 94.51 | 2.48 | 2.81 | 0.20 |
| 末图 L0 | 139973 | 13.93 | 7.77 | 52.21 | 78.40 | 86.80 | 12.98 | 0.19 | 0.04 |
| 末图 L1 | 139973 | 13.48 | 7.77 | 52.21 | 78.40 | 86.80 | 12.98 | 0.19 | 0.04 |
| 末图 L5 | 198697 | 16.46 | 4.97 | 65.36 | 87.31 | 93.05 | 3.47 | 3.46 | 0.02 |
| 末图 L5V | 195469 | 16.68 | 4.99 | 64.76 | 87.50 | 93.16 | 3.26 | 3.54 | 0.04 |

L5 比 L0 多用 58724 个高斯。将两份末图冻结，再将 L5 按 L0 最终点数做如下读出。uniform 为按稳定 ID 等间距取样，support 优先保留匹配次数多的行，在同次数的候选内等间距取样。area 使用 uniform 的同一批点，额外把切向标准差乘以点数比的平方根。这只补偿名义面积，不能保证重叠、遮挡或真实命中完全相同。三种干预都在封存后做，原始轨迹、历史拟合和候选筛选仍不同，不是在线点数上限或等耗时结论。

| 轨迹与封存后干预 | 点数 | PSNR dB | 命中 L1 cm | 2 cm % | 过近 % | 过远 % | 漏面 % |
|---|---:|---:|---:|---:|---:|---:|---:|
| [fr2/xyz](../results/v3/opt/count/2_xyz_count_summary.csv) L0 | 139973 | 13.93 | 7.77 | 52.21 | 12.98 | 0.19 | 0.04 |
| fr2/xyz uniform | 139973 | 15.86 | 5.16 | 67.26 | 2.92 | 4.58 | 0.05 |
| fr2/xyz area | 139973 | 16.25 | 5.00 | 64.18 | 3.87 | 3.12 | 0.02 |
| fr2/xyz support | 139973 | 11.90 | 3.88 | 65.32 | 2.01 | 2.96 | 4.39 |
| [fr1/desk](../results/v3/opt/count/desk_count_summary.csv) L0 | 192919 | 13.06 | 10.74 | 21.88 | 20.19 | 1.48 | 0.76 |
| fr1/desk uniform | 192919 | 13.04 | 7.44 | 31.00 | 7.83 | 5.36 | 2.04 |
| [fr1/xyz](../results/v3/opt/count/xyz_count_summary.csv) L0 | 115189 | 14.31 | 6.51 | 48.55 | 10.02 | 1.31 | 0.60 |
| fr1/xyz uniform | 115189 | 13.00 | 6.86 | 36.36 | 3.31 | 8.41 | 1.35 |

同点数下，fr2/xyz 的 2 cm 和颜色收益仍在，但过远明显增加。按匹配次数优先保留点，在 fr2/xyz 上得到最低命中 L1，同时漏面上升且颜色退化。仅以命中像素为分母会掩盖这项损失。fr1/desk 的初始改善主要在几何，fr1/xyz 的失败也不能靠抽稀逆转。三组共 615 个读数，逐图明细见 [fr2/xyz](../results/v3/opt/count/2_xyz_count.csv)、[fr1/xyz](../results/v3/opt/count/xyz_count.csv) 和 [fr1/desk](../results/v3/opt/count/desk_count.csv)。

~~~bash
python -B experiments/v3_map_live.py "$TUM/rgbd_dataset_freiburg2_xyz" \
    --track "$TRACK/2_xyz/C7/track.csv" --folder work/opt/live/2_xyz_C7
python -B experiments/v3_map_live_report.py --source work/opt --output work/opt/fr2_live 2_xyz_C7
for key in 2_xyz 1_xyz 1_desk; do
    python -B experiments/v3_map_count.py "$TUM/rgbd_dataset_freiburg$key" \
        --folder "work/opt/live/${key#1_}_C7"
done
~~~

## fr2/desk 的不完整参考与固定观测对照

[逐次写图可用性](../results/v3/opt/fr2_desk/availability.csv) · [求解相机索引](../results/v3/opt/fr2_desk/schedule.csv) · [轨迹和初始图](../results/v3/opt/fr2_desk/prefixes.csv) · [快照](../results/v3/opt/fr2_desk/steps.csv) · [逐帧](../results/v3/opt/fr2_desk/scores.csv) · [汇总](../results/v3/opt/fr2_desk/summary.csv) · [偏轴与深度检查](../results/v3/opt/fr2_desk/checks.csv)

本段属于训练空间。原始 RGB 2965 帧、深度 2964 帧，20 ms 严格时间差内匹配 2893 对。排除歧义动捕时间戳后，仅 2223 对有匹配参考。原定 72 个查询中 18 个没有参考位姿。所有臂均保留 72 个查询索引，18 个缺参考的指标留空，实际评分为 54 个查询、12990465 条有效深度射线。相邻轨的传感器输入为 2821 对。

| 代号 | 轨迹来源及实际写入 | 每个末图的点数 |
|---|---|---:|
| supplied | 给定轨，362 次预定写入中 275 次有参考位姿 | 370743 |
| C0 | 只读传感器的相邻轨，362 次均可写入 | 536202 |
| matched | 轨迹估计沿用 C0，离线仅取 supplied 的 275 个写入时刻，窗口采样沿用 supplied 已封存的逐步索引 | 465808 |

matched 不读取参考位姿值来替换相机，但参考是否可用以及给定轨的相机采样规则会影响被选观测，故只计离线归因。与 supplied 的写入时间戳、优化 32 步每步三张图的索引逐项核对。与 C0 的比较包含写入频率和视角日程的变化。即使给两种轨迹相同输入，匹配、融合与新增仍会产生不同的点数。

原生 Tiled 下，给定位姿时 D0、D4、D5 的过近率分别为 99.9966%、99.9997%、99.6700%，C0 的三份图均为 100%。matched 的 D0、D4 同为 100%，D5 为 99.9982%。原始参考深度最小值为 0.6886 m。仅给定相机 D0 的 54 个中心像素，5 至 6 cm 薄层的不透明度最低已达 0.659。保留原读出后，按相同限幅约定复测如下。

| 相机与末图 | PSNR dB | 命中 L1 cm | 2 cm % | 5 cm % | 10 cm % | 过近 % | 过远 % | 漏面 % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| supplied D0 | 13.82 | 23.74 | 17.03 | 38.51 | 63.12 | 36.24 | 0.12 | 0.53 |
| supplied D4 | 15.04 | 14.03 | 39.75 | 65.92 | 79.45 | 18.66 | 1.36 | 0.53 |
| supplied D5 | 15.29 | 9.24 | 42.44 | 72.44 | 86.45 | 9.11 | 3.83 | 0.61 |
| matched D0 | 11.05 | 59.33 | 3.04 | 8.77 | 13.68 | 83.24 | 2.03 | 1.05 |
| matched D4 | 10.69 | 51.05 | 5.25 | 12.95 | 22.36 | 70.09 | 6.45 | 1.10 |
| matched D5 | 10.68 | 45.02 | 7.23 | 17.52 | 29.10 | 58.55 | 10.87 | 1.49 |
| C0 D0 | 11.01 | 59.65 | 2.99 | 8.71 | 13.44 | 83.67 | 1.92 | 0.97 |
| C0 D4 | 10.64 | 50.71 | 5.78 | 13.71 | 23.21 | 69.90 | 5.89 | 1.00 |
| C0 D5 | 10.70 | 42.93 | 8.20 | 19.15 | 31.51 | 57.19 | 10.04 | 1.26 |

全部 486 个可评分的状态和相机组合中，有 485 个中心像素在 5 至 6 cm 薄层内累积不透明度超过 0.5。扩展到 10 cm 时全部超过 0.5，限幅后全部中心像素在 0.30 m 内无贡献。两种渲染实现、三轨、三种地图共有 1296 行，972 行可评分。偏轴故障会使未经限幅的几何评价失去区分度。限幅后即使给 C0 和参考轨完全相同的 275 张图与优化采样，D5 仍有 45.02 cm 对 9.24 cm 的命中深度误差差距。C0 自主轨按自身完整时钟加入另外 87 张观测后仍有 42.93 cm。此处不能将差距单归于缺少写入帧。C0 的 D5 同时损失颜色、增加过远和漏面。输入可用性、投影与轨迹误差均需分开。独立基准的 supplied 和 C0 输入图校验指纹通过。matched 没有独立基准图，prefixes 表的 benchmark_match 记为 0。

~~~bash
root="$TUM/rgbd_dataset_freiburg2_desk"
base=work/opt/2_desk_supplied
for arm in supplied C0 matched; do
    flags=()
    diagnostic=()
    if [ "$arm" != supplied ]; then flags=(--track work/base/2_desk_40/track.csv); fi
    if [ "$arm" = matched ]; then
        diagnostic=(--mask "$base/frames.csv" --fixed-schedule "$base/D5_steps.csv")
    fi
    out="work/opt/2_desk_$arm"
    python -B experiments/v3_map_transfer.py "$root" --folder "$out" --gpu-fraction .095 \
        "${flags[@]}" "${diagnostic[@]}"
    python -B experiments/v3_map_near.py "$root" --folder "$out" "${flags[@]}"
done
python -B experiments/v3_map_near_report.py --source work/opt --benchmark "$BENCH" \
    --output work/opt/fr2_desk --verify-matched 2_desk_supplied 2_desk_matched 2_desk_C0 \
    2_desk_{supplied,matched,C0}
python -B -m unittest discover -s tests -p 'test_v3_map*.py' -v
~~~
