# D57 的 v8、v9 队列与验收

## 本轮完成状态

[全量回执统计](../results/v9/final_receipts.csv)由 D57 执行 `python -B -m experiments.v9_overview --full --csv` 产生。132 条队列记录，123 条正常验收，1 条构建，8 条早期失败或阻断保留并有对应接续，现无等待或未处置失败。合计 3,125 份成功子回执、26,068 项声明输出、128,137,406,862 个逻辑字节，150 个模型终点。程序另计 16,897 条封图记录和 1,120 条计时地图核验，不宜合并为独立样本。v9_series、v9_clip、v9_shared_clip 与 v9_clock 均完成，不要按下方说明重复启动。

[最后一批缓存](../results/v9/storage_recent.csv)在四组原始表和读回表均与 GitHub 一致后，核对退出码、内容、权限、传感器标识、占用与依赖。440 个只读输入路径对应 8 份内容，归并相同文件后节省 4,333,830,912 字节，所有路径保留。与 [初次](../results/v8/storage.csv)、[录制](../results/v8/storage_timed.csv)、[后续](../results/v8/storage_followup.csv)、[客厅](../results/v8/storage_icl.csv)、[办公室](../results/v9/office_storage.csv)、[颜色](../results/v9/storage_color.csv)累计 109,890,818,616 字节。该数为逻辑去重与传输包合计，不是磁盘净增量。源码、终点、优化器、原始输入及声明输出均保留。修改归并文件前必须在新目录建立独立副本。

## 2027 年 1 月 1 日开始读取 v9

在本轮 D57 检出根执行下列只读检查。v9 沿用 v8 的 SG_RUN、原生库和 tmux 会话前缀。新入口兼容第 28 节前景复画导入失败与修复，旧入口被办公室登记固定，仍保存当时的检查规则。

```bash
git status --short --branch
source experiments/v8_env.sh
python -B -m experiments.v9_overview
tmux list-sessions -F '#{session_name}' | grep '^sg8-'
tail -n 8 "$SG_RUN"/log/v9_clock_time_*.log
tail -n 8 "$SG_RUN"/log/v9_shared_clip_time_*.log
```

- v9_clock 是 8 轮、每轮 7 个四录像进程，共 56 次。看到 admit 是请求 GPU，不代表已启动。看到 checked 表示本项有退出值和输出身份。训练或其他工作可以在计时开始后加入，仍以实际 foreign 和 unknown 采样分组。不要结束其它 GPU 进程来制造空闲。
- v9_clip 是 24 个逐录像进程，在 v9_clock 完整签收后才启动。v9_shared_clip 单列另一种共享负载，未在每条命令前等设备空闲。其调度进程占用、其他进程占用和整卡能量单独记录。两组的时间、进程与来源分别读，不得变成一组 48 次干净配对。
- v9_office_score 和 v9_trim 在等待一个共享设备的非计时窗口提前完成全部计算。原来的接续命令在 v9_clock 成功后通过已有子回执再次核对。先看 advance_v9_office_score.txt、advance_v9_trim.txt、同名顶层 JSON 和各自的 25、31 个成功子任务。顶层退出码产生的时间可能晚于实际开封和制图时间。没有另一次评分或重新挑选模型。
- v9_trim_boundary 首次导入的 LAYER 与 LAYERS 名称不符，没有产生试验文件。v9_trim_edges 已分别回读第一和第三折，原始四行在两种减法顺序下的过近计数各相差 1。源程序仍按原规则计总数。v9_office_account 也保留室内公开数据上的对应单像素案例。原样运行 v9_office_check 的计分验证会停在这条恒等式，核对原登记用 --sealed，复算原结果用 v9_office_account --check。
- 所有原生测时目录作为已签收文件只读使用。coarse.bin 和 fine.bin 中有经过 SHA-256、权限、大小和占用检查后归并的硬链接。需要修改输入时，在新的任务目录生成独立文件。原始观测、权重、优化器和恢复依赖不删除。

### 单组回执与终图

```bash
for tag in v9_clock v9_clip v9_shared_clip v9_series v9_office_score v9_trim v9_order v9_certificate
do
  if test -f "$SG_RUN/receipts/$tag.exit"
  then
    printf '%s ' "$tag"
    cat "$SG_RUN/receipts/$tag.exit"
  fi
  if test -f "$SG_RUN/log/$tag.out"
  then
    tail -n 4 "$SG_RUN/log/$tag.out"
  fi
done
python -B -m experiments.v9_overview --full --csv
```

完整检查会读原文件与对应提交的程序。在测速时避免反复做大规模磁盘扫描。用 `python -B -m experiments.v9_verify` 从已同步到 Git 的数据复算，无需接触私人材料。加 `--history` 连同入场时的全部 Git 对象重读。加 `--github` 使用已授权的 GitHub CLI 核对三批推理权重清单。在环境不具备模型或设备时，只报告离线核对。

### 汇总 PSNR 的跨平台复算

曾在 Linux 上得到 71/79。保留原 CSV、网页和判据，检查全部差异。八份 CSV 的 120 个数值分别涉及 PSNR 和其线性组合，最大绝对差约 3.55 × 10⁻¹⁵。网页内嵌的 PSNR 也有末位差异。原因是两台主机对相同浮点比值求常用对数时，相邻的两个表示值在少数输入上不同。用同一个对数实现后可原字节恢复。

[复算函数](../experiments/v9_psnr.py)只统一有非零误差的合并计算。输入仍是正整数通道数和原始平方误差，商先转为 binary64，十进制上下文 60 位求对数，转回 binary64 后乘十。逐表、网页的原始逐字节检查继续执行。没有给相等检查添加容差，也没有重算替换原先公布的结果。这一现象与深度阈值处两种减法次序的单像素差异分别处理。

### 后继关系

[原队列](../experiments/v4_queue.py)要求所有父回执摘要匹配才会使用已完成的子结果。[tmux 会话](../experiments/v8_tmux.sh)保存真实退出码。[组间接续](../experiments/v8_after.sh)检查上游退出和会话是否存在。[非计时工作](../experiments/v9_between.py)仅在可用的非计时阶段执行指定复核。依赖检查不设置最长训练时间。不要从本文直接重复启动历史组，也不要使用同名空文件代替成功。

## v8 的历史操作说明

[主规划](IROS_SYSTEM.md) · [研究记录](V8.md) · [实验台账](../logs/2026-12-31.md) · [公开复跑](V8_REPLAY.md)

## 从已有现场开始

以下命令用于本轮 v8 的 D57 检出根。G、H 是跟踪文件副本。检查时不创建新试验目录。

```bash
git status --short --branch
git rev-parse HEAD
source experiments/v8_env.sh
python -B -m experiments.v8_overview
```

主脚本按 `sg8-` 前缀读取 tmux，按每组顶层退出码和 DAG 回执检查成功。活动会话包括正在等待上游的会话。只看到 tmux 名称无法确定子任务成功。看最近阶段时读相应的顶层日志，或者用 tmux 的 capture-pane。保留失败文件。

```bash
tail -n 12 "$SG_RUN/log/flow.out"
tail -n 12 "$SG_RUN/log/isolate.out"
python -B -m experiments.v8_overview --full
```

默认复核组内前后继关系、每个子回执和日志摘要、文件存在与大小、封存清单与回执是否逐项相等、四组训练的权重和优化器登记、计时读回文件的编号与长度。默认模式不能发现字节数相同的文件替换。`--full` 还重读每项登记输出、每个记录提交中的直接入口程序、计时地图、登记相机和自研初图、准入低分辨率传感器及配准表。完整核验磁盘读量大，放在计时之后。

`--csv` 只输出分组计数，保留非零错误返回。sealed 是封存清单中的物理文件数，含原样、控制与多个步骤。timed 是从独立计时批次回读的地图数。models 是成对登记的网络和优化器终点。三项含义不同。outputs 与 bytes 统计声明的输出路径和长度，排除未列入子任务回执的附属文件，不等于实际磁盘占用。反向核验只覆盖登记的源文件，依赖模块、环境与编译选项应另看对应提交与构建回执。

## 有依赖的实验

新实验使用从未出现的名字。先为每个可验证的工作单元指定输入、文件清单、校验条件和失败处置。单个模块以 [v4_queue.run](../experiments/v4_queue.py) 明确各个子任务、上游和最多六个工作槽。制图在读取评价视角前落盘，每组评价校验全体上游。训练中写出权重、优化器及步数，后续验证按文件复核。四段整批计时独占本项目计时锁，检查 GPU 进程与采样，保留其它任务导致的重叠，不干预其它项目。

[v8_tmux.sh](../experiments/v8_tmux.sh) 只接受干净检出、无同名回执和日志的新组。下面是语法说明，不要用已有名字重复启动。

```bash
bash experiments/v8_tmux.sh "$NEW_GROUP" python -B -m "$NEW_MODULE"
bash experiments/v8_tmux.sh "$NEXT_GROUP" bash experiments/v8_after.sh "$NEW_GROUP" python -B -m "$NEXT_MODULE"
```

[v8_after.sh](../experiments/v8_after.sh) 等待已存在的上游。上游成功且顶层回执落盘后执行后继命令。无上游会话且没有回执、上游失败或文件不符均不能当成功。没有按时长终止、定时启动或静默换参。当前进程的每个实验组可以在断开终端后继续，服务重启后必须先核对已产生文件与日志。旧版训练、正式留出和已有成功组不因恢复会话自动重跑。

## 来源和保护

D57 以 v7 及更早版本为只读输入。旧权重、优化器、源码、训练依赖和相机登记不随本轮清除。对复用的相同传感器缓存只读打开，禁止原地写。复测采用新的输出目录。改动时先看 G、H、D57 与 GitHub 的分支和差异。提交时只加明确文件，保留日记和项目入口。官方学术加速入口如提示停止维护，按实际状态记录，经已授权的 GitHub 通道按提交树、父标识和两条分支回读。不要添加第三方代理。

私人走廊仅对外发布分折汇总。不得上传图像、轨迹、可逆地图、原始文件摘要或本地路径。公开训练数据也须按数据许可筛选，设备和目录不能当作发布许可。

## 新 TUM 下载的接续

prospective_data 的三个直连下载由本次工作主动切换线路。只对已核准的 Python 下载进程发出中断，退出记录为 −2。该批另三段成功，已按原回执保留。prospective_input、prospective_maps 的前置检查拒绝放行，两个主程序均未运行。保持当时的退出码和失败日志。

有效接续顺序为 source_resume、transfer_input、transfer_maps。source_resume 只补前述三段，核对已取得前缀及总长度，重新核对其余三段已有签收和合计六份归档。两组原始阻断和一组部分完成在 v8_overview 中分别标注。任一后继失败仍应退出非零。若需要对已经核准恢复的中断也报非零，可用 `--strict-history`。

## 合成压力对照接续

首次 icl_strong 导入了不存在的 SENSORS 符号。没有创建外部任务、分辨率目录和组回执。下游 icl_geometry 在前置退出检查处结束。保留两个最初的顶层非零记录。有效入口为 icl_strong2 与 icl_geometry2。后者只在前者签收成功后启动。两次都未覆盖旧结果。v8_overview 将导入失败与等待条件未成立分开计，两组恢复仍各自检查内容。

v8_icl_data 中实际使用 MODES 表示两种测深来源，补测修正为显式别名。修正后另做客厅 2 前 12 帧的外部接纳预检。320 和 640 宽均逐一返回并保留所有关键帧，点数分别为 4,687 与 17,727。正式完整比较仍从空图开始，接入前缀不计入对照。

## 读图时钟接续

read_cost 的 40 个进程将计时写入结构化 JSON，正常运行无终端打印。原始队列要求 40 个标准输出日志也大于一字节，因而计时程序正常退出后未通过文件验收。read_cost 的失败、原来的相机收据、空日志和全部调用均保留。新建队列时只把结构化文件列作运行结果。

[read_resume](../experiments/v8_read_resume.py)仅适用于该次特定故障。先检查原始代码版本及上游、八轮程序顺序、各场景地图身份、40 个结构化文件和原日志、160 个文件读入和 6,480 次计时。然后按原组重绘并比较首轮、热读、第三次读取和批量评分。只在全部通过后签收。不得再跑计时以替换原来的机器负载。

## 支撑面与学习模型分开核验

support_transfer 的旧表 support_read.csv 是四个内部物体的 88 行。support_field 的新表 support_field_read.csv 是 39 个场景与网格组合的 624 行，子回执仍指向各自的原分表。首次合计时两个汇总同名，D57 的临时总表被替换。先核对两个队列的原分表与签收，再将新表写入独立文件、从旧分表恢复原汇总。与 Git 旧表、39 份新分表合计逐字节相同。修复后的入口会先拒绝同名既有汇总。两代实验原始地图和所有子回执未改动。

contrast_maps 等待 contrast_fit 的退出与签收。自动检查 27 份参数、优化器、共同前序模型与每个 480 步终点，五组写入全部验收后自动评分。对同名作业不允许重跑。检查时区分训练完成、封图、原始参考对回、独立干预的实际读回。

## 图层影响范围的分辨率恢复

address 的编码与 19 个分段读图首轮成功。仅绘制光学接触标记的路径初版固定为 640×480，ETH3D 的六段使用各自标定后网格，因掩码尺寸不一致失败。原始图与其余读图保留。address_sizes 先检查全部 44 个已完成子回执、相应输出与六个原始错误记录，只在对应位置尚无结果时读回六个片段。按每份 RGB 的实际高度宽度绘制标记，不做插值。首轮及接续的状态都交给 v8_overview 核对。
