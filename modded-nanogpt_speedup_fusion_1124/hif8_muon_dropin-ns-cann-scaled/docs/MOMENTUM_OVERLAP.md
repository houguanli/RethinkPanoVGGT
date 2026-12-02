# 把 HiF8 动量处理放进现有通信和 NS 窗口

2026-11-04，0.2.2 实验候选。目标是 **加入 HiF8 后，完整训练 iteration 不增加耗时**。用户反馈为 1426 ms 增加约 17 ms，约 1.19%；这是用户训练机的观测，并非下文 238 微基准。真实设置为普通 Muon + AllToAll，NS 已使用提供的 CANN 乘加算子，master 保持 FP32。

## 这次具体移动了什么

原代码已经有 AllToAll 与 NS 的流水，但 `_update_muon_momentum()` 一开始就处理全部参数。因此，反量化、FP32 动量更新、Nesterov、重新编码都排在通信／NS 之前。已有 `overlap_allgather_ns` 属于 FsdpMuon，不能解决普通 Muon 的这个问题。

新开关 `communication.overlap_momentum=true` 将普通 Muon 按原 bucket 路由分批处理。一个旁路 stream 处理动量、打包并发起原来的异步通信；主 stream 等当前 bucket 就绪后运行原来的 NS 和 FP32 参数更新。只预取下一个 bucket，不创建全模型 FP32 动量缓存。

```text
进入 optimizer.step：梯度归约、unscale、clip 已完成
                     │
旁路 stream   动量0 → 通信0发起 → 动量1 → 通信1发起 → 动量2 → 通信2发起 ...
                      │                   │                   │
主 stream        等bucket0 → NS0/更新0 → 等bucket1 → NS1/更新1 → ...
                                                            → 等状态写完
```

每个动量 producer 仍在一次 kernel 中完成：旧 HiF8 动量反量化／inverse companding → FP32 动量更新 → BF16 Nesterov 输入 → 新动量 companding／分组量化／q+scale 写回。NS 的系数、归一化、输入 dtype 和矩阵乘加接口均未改变，NS 没有改成 HiF8 matmul。

AllToAll 的 split、进程组、bucket 顺序、owner 和参数回写继续调用提供代码的原方法；改动是调用所在 stream 和就绪事件。主 stream 只等待当前 bucket，不等待下一个 bucket。每个 Muon 参数组的 step 只增加一次。空 bucket 仍参与通信。函数返回前向主 stream 插入状态完成依赖，checkpoint、下一步及计时包含量化尾部。

这仍是实验接入，尚无实际多 rank AllToAll 的本版验收结果。CPU 控制测试将 collective 发起／等待／NS 调用顺序与原 `Muon.step` 逐项比较；它不能替代 HCCL 运行。

## 已有同卡实测：只改提交方式不够

238 已在 `/data/g84409744/cann_ops_nn_install_20261104` 部署隔离的官方 CANN 9.2 和自带 `cann_ops_nn` 1.0.1，成功执行真实 V2 算子。[部署来源与哈希](validation_data/cann920_deployment_20261104.json)及[本地编译清单](validation_data/queue_build_20261104.json)可核对。系统默认 CANN、驱动和训练环境没有替换。安装助手可从当前 CANN 的 `python/site-packages` 找到配套 wheel，并核对底层 `aclnnFusedMatmulV2` 两个必要符号。

下表为物理卡 **4、Ascend950PR_957b、112 GiB HBM**，torch/torch_npu 2.10 的真实 NPU 结果。单位 μs；每组 10 次预热、101 样本 × 3 轮，每次完整同 stream 256 MiB 驱逐在计时外。未检测到同卡进程干扰。每组只有一个 FP32 参数矩阵，包括动量、5 轮 BF16 NS、weight decay、参数更新，不含通信／前后向。从已初始化的状态测稳态；首步迁移和能力探针在正式计时前完成。

| Shape | 原始动量 + CANN NS | 融合 FP32 + CANN NS | 融合 HiF8 + CANN NS |
| --- | ---: | ---: | ---: |
| 128×512 | 75.435 | 74.570 | 77.669 |
| 4096×2048 | 1811.076 | 1786.902 | 1959.132 |

以上是直接入口。第一次原生队列入口在 4096×2048 上得到 FP32 1763.418 μs、HiF8 1946.939 μs；量化增量仍在，小矩阵结果波动较大。后来长跑发现该初版的张量释放／事件等待问题，所以它仅作为历史测量，不建议部署。后续绑定改成任务只捕获原始指针，在调用线程登记存储所属 stream，并重新编译、验证。

单独 NS 的 128×512 BF16 对照是原始表达式 86.50 μs、实际 CANN NS 62.99 μs。用户的两组已经使用同一 CANN NS，这项收益不能抵扣新增量化成本。旧 CANN 9.1／旧 NS 的数字也不能混入本次比值。

## 单独看两个自写动量 kernel

另一轮固定物理卡 **1、Ascend950PR_957b、128 GiB HBM**，shape 61440×2048，FP32 gradient、gamma=2.5、group=128、m=15。下面是 NPU event 耗时，单位 ms；每组101样本×3轮，同stream逐次256 MiB驱逐，未检测到同卡干扰。

| 动量后端 | 裸入口、预分配输出 | 包内入口 |
| --- | ---: | ---: |
| 融合 FP32 | 1.2476 | 1.2479 |
| 融合 HiF8 | 4.4391 | 4.4390 |

裸入口 HiF8 / FP32 为 **3.558×**；两种入口的对应输出逐值相同。因此裸 kernel 层已经有明显增量，不能仅归因于 Python 回退。这一轮不含NS、通信或训练loss，也不是用户A5上7.2倍的复现。[完整样本及设备、源码哈希、1342次调用/驱逐记录](validation_data/momentum_raw_20261104.json)。

这里不能用入口耗时接近来排除host开销：NPU event计时之前的驱逐仍在异步运行，部分Python准备可能与它重叠。这些历史样本只表述为NPU event数据；同步后再开始的host wall需要另测，不能混进同一列。

## 当前流水结果：尚未掩盖量化增量

同一物理卡4，4个独立矩阵／4个本地bucket，四组均使用同一官方CANN NS和修正后的原生队列入口。主stream与两个测试旁路stream每次均独立256 MiB驱逐，计时覆盖状态尾部。单位μs；每组101样本×3轮。

| 每个矩阵shape | FP32串行 | FP32流水 | HiF8串行 | HiF8流水 | HiF8流水 / FP32串行 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128×512 | 274.212 | 339.269 | 287.915 | 333.973 | 1.218× |
| 4096×2048 | 6987.985 | 7004.065 | 7804.256 | 7803.813 | 1.117× |

**这轮优化失败。** 中档加入HiF8后增加815.828 μs，约11.67%，流水几乎没有减少HiF8的额外耗时；小矩阵还多了调度开销。不能把它写成“通信／NS已掩盖”。本轮没有通信，因此下一步仍需真实AllToAll窗口验证，不能把本地双stream当作通算融合验收。

同一后端串行／流水在128×512上连续500步，参数、动量及q/scale逐值相同；4096×2048检查3步。有效轮次5045次被测调用，每次主stream完整驱逐，注册旁路stream另计逐项aux_flush，未观察到同卡干扰。这项通过只证明调度保持已有数值，不代表压缩精度或训练loss通过。

## 根据真实时间线增加NS准备门控：仍未达标

[实际设备时间线图](validation_data/pipeline_hardware_timeline_20261104.svg)显示提前提交的动量会与NS自己的Vector准备阶段交叠；不是所有等待区间都能直接拿来隐藏量化。新增独立实验值`communication.momentum_prefetch="ns_ready"`：NS先按原代码完成转置、归一化、reshape和contiguous，在第一次Gram matmul之前记录event，producer stream等它之后才处理下一bucket。当前bucket没有本地NS时，在完成它的原路由后继续提交，避免空bucket停住全局collective序列。

这只改变提交依赖。NS表达式、dtype、BF16舍入、AllToAll split与collective顺序、FP32 master更新均不变，不创建FP32动量暂存。原始`early`行为保留为默认；两种流水都仍默认关闭。对应独立配置为`fp32_cann_scaled_ns_ready.json`和`hif8_cann_scaled_ns_ready.json`。

新一轮固定物理卡**1、Ascend950PR_957b、128 GiB**，相同CANN9.2/Torch2.10、4个独立矩阵、相同CANN NS；每组101样本×3轮，单位μs：

| 每个矩阵shape | FP32串行 | FP32原流水 | FP32 NS准备门控 | HiF8串行 | HiF8原流水 | HiF8 NS准备门控 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 128×512 | 263.346 | 268.731 | 265.391 | 279.180 | 369.618 | 377.966 |
| 4096×2048 | 6790.427 | 6797.928 | 6745.296 | 7659.405 | 7657.303 | 7664.414 |

**门控方案仍失败。** 中档HiF8门控比FP32串行增加873.987 μs（约12.87%），比HiF8原流水还增加7.111 μs；不能说量化已被掩盖。FP32也有自己的调度变化，所以还应看同门控的HiF8 / FP32，约1.136×。小矩阵HiF8流水波动明显：原流水三轮均值488.810、344.892、275.153 μs，门控509.053、348.539、276.308 μs；全部样本保留，未删掉较慢轮次，也不据此声称稳定收益。

同一后端下，两种流水分别与串行版在128×512连续500步、4096×2048检查3步，参数及动量state逐值相同。7711次被测调用与主stream驱逐逐项配对，所有注册旁路stream另计完整驱逐，未检测到同卡干扰。[完整数值、所有轮次/样本、设备及源码哈希](validation_data/pipeline_ns_ready_20261104.json)。这依旧是本地完整Muon.step，无HCCL/backward，也不代表A5训练loss通过。

随后在**同一物理卡1**分别采了两种策略各3步，均通过映射、任务完整性及无干扰核验：

| 策略 | 3步动量与NS matmul的时间交集占比 | 每步动量kernel总时长 | 每步NS matmul总时长 |
| --- | --- | --- | --- |
| 原提前预取 | 0%、25.9%、27.3% | 1.269–1.312 ms | 5.338–5.643 ms |
| NS准备门控 | 79.7%、79.6%、79.6% | 1.536–1.538 ms | 6.263–6.269 ms |

门控将第一次NS matmul的开始推进到第一个动量启动后约0.494 ms（原约1.107–1.412 ms），因此设备上确实改变了流水；但并发时kernel区间也变长。这说明**时间重叠不等于延迟被免费掩盖**，与上面的正式整步失败一致。具体带宽、向量或配对核的争用仍需硬件PMU区分，本轮没有采PMU。两份trace用于调度诊断；正式对照恢复同一初值，数值与耗时以上面的独立验证为准。

| 原提前预取，实际设备区间 | NS准备门控，实际设备区间 |
| --- | --- |
| ![原预取](validation_data/pipeline_trace_card1_early_20261104.svg) | ![NS准备门控](validation_data/pipeline_trace_card1_ns_ready_20261104.svg) |

[原预取设备区间与scope](validation_data/pipeline_trace_card1_early_20261104.json)、[门控设备区间与scope](validation_data/pipeline_trace_card1_ns_ready_20261104.json)。两边使用同一CANN NS、同一物理卡及容量；没有把物理卡5的旧图用作本轮速度对照。绘图仅使用设备任务起止时间，CPU API返回时间不当作kernel时长。

实际厂商NS的另24组精度检查固定物理卡5、同为112 GiB：BF16/FP16、2D/3D/4D、三档幅度，与独立保存的用户循环全部逐值相同。对同初值FP32 NS的相对L2：BF16约0.5837%–0.6842%，FP16约0.0764%–0.0871%；均为矩阵输出误差，不是loss。全部704次调用有独立同stream驱逐，未观察到同卡干扰。

[完整原始样本、精度记录、版本、源码哈希、计数和干扰快照](validation_data/cann_actual_20261104.json)包括先前调度实验，最终流水对应`momentum_pipeline_safe_02`。两轮在张量释放／事件记录处阻塞的早期原型不参与性能均值；其后修改了队列生命周期，再重跑全部流水。单stream500步提交一致性和16步无同步混合调用也已重跑通过。

## 安装与实验配置

在目标 A5 的训练 Python/CANN 环境重新编译，PR 机器才选 `a5pr`。不复制 238 的 `.so`。

```bash
bash install.sh --python "$(command -v python)" --target a5 --rebuild \
  --with-cann-ops-nn --optimizer-file /path/to/training/optimizer/muon.py
```

若训练环境已装好配套 `cann_ops_nn`，可省略 `--with-cann-ops-nn`。当前 CANN 没有配套 wheel 或底层 V2 符号时，助手明确报错，不升级 CANN 来绕过。

| 配置 | 动量 | 调度 | 用途 |
| --- | --- | --- | --- |
| `fp32_cann_scaled_queue.json` | 融合 FP32 | 原顺序、原生队列 | 同提交方式的串行基线 |
| `hif8_cann_scaled_queue.json` | 融合 HiF8 | 原顺序、原生队列 | 隔离量化净成本 |
| `fp32_cann_scaled_pipeline.json` | 融合 FP32 | 按 bucket 流水 | 排除通用调度改进的影响 |
| `hif8_cann_scaled_pipeline.json` | 融合 HiF8 | 按 bucket 流水 | 检查量化是否被掩盖 |

四组均使用同一 `cann_scaled` NS，gamma=2.5、group=128、m=15，master FP32。流水只支持普通 Muon、每个 optimizer 一个 NPU，不支持 virtual_allocator 或 FsdpMuon；默认关闭。同一设备不要并发运行多个独立的本包 producer stream。

```bash
export HIF8_MUON_CONFIG="$(pwd)/configs/hif8_cann_scaled_pipeline.json"
# 继续使用原训练启动命令。
```

所有梯度必须按原框架约定在 step 前就绪。这里没有向 backward 注册提前更新钩子。不能把本 bucket 的完整动量更新放到它自己的 AllReduce 之前；单独提前解码需要额外的、有限大小的 FP32 暂存和框架就绪事件，尚未实现。不能为掩盖耗时重新保存整模型 FP32 动量。

## 验证与验收边界

```bash
# 卡号先确认健康、空闲；238 禁止物理卡0。
python -m hif8_muon_dropin ns-check --physical-card 4 \
  --output runs/pipeline_new_01 --shapes 128,512 \
  --dtypes bfloat16 --magnitudes 0.01 \
  --check-submission --submission-steps 500 \
  --check-pipeline --pipeline-steps 500 --pipeline-buckets 4 \
  --pipeline-shapes 128,512 4096,2048 --benchmark-pipeline
```

本地流水测试调用真实交付的普通 Muon 类，使用独立矩阵作为 bucket，运行真实 CANN NS。它比较同一动量后端的串行／流水参数和 q/scale 是否逐值相同；不伪造 HCCL 结果。每次调用前，主 stream 和所有注册的旁路 stream 都各自读写完整 256 MiB，并在计时前汇合。计时结束在最终状态依赖之后，记录全部样本、设备、源码哈希、主／旁路 flush 次数和干扰。

判断“掩盖”要比较完整流水时间，不是看异步 API 是否立即返回。还要同时比较 FP32 流水与 HiF8 流水，防止把普通 FP32 同样能获得的调度收益全部算给量化。CANN NS 的融合矩阵乘加也会用向量核，不能先验假设它给量化留出足够资源。

最终验收仍在用户 A5 的真实训练中：同卡、同 checkpoint、同数据顺序、同 NS、相同通信，检查训练 loss、NaN、完整 iteration 时间及峰值显存。此前 fused/native HiF8 的第 5 步 0.618% 参数 L2 超过 0.5% 技术门槛的失败继续保留，不能用新流水一致性检查替代，也不能把矩阵 L2 当成 loss 偏差。

## 用户 per-step 截图：第2个实例是主要问题

截图的 #1/#2 是 Muon optimizer 实例，表头为 per-step；不是构造函数或一次性初始化。下列是用户 A5 目标机的观测，单位 ms，不能与238结果合并计算比值。

| 实例 | momentum FP32→HiF8 | momentum增量 | wall FP32→HiF8 | wall增量 |
| --- | --- | ---: | --- | ---: |
| #1 | 0.499→3.157 | +2.658 | 55.049→55.518 | +0.469 |
| #2 | 4.030→29.085 | +25.055 | 70.057→95.089 | +25.032 |

#2的NS为55.188→55.177，参数更新7.634→7.636，comm wait 0.028→0.028。新增动量耗时几乎全部落到wall，wall增加约35.7%，当前实现未达标。#1各阶段和wall不能简单相加；也不能把comm wait当作通信总时长。

FP32和HiF8两个融合producer都是本包自写kernel。应区分真实融合kernel成本、原生回退、反复state迁移及精度诊断同步，不能仅凭耗时猜原因。

在当前config已有的diagnostics对象中追加path_summary_steps=3，其他字段（包括enabled）原样保留；此前没有diagnostics对象时可添加：

```json
"diagnostics": {"path_summary_steps": 3}
```

前3次step后输出`HIF8_MUON_PATH_SUMMARY`，用optimizer实例ID区分两套实例。它只读取host元数据和已经执行的计数，不做`.item()`、norm、finite扫描、数据复制或NPU同步。日志本身有host开销，定位后把`path_summary_steps`设回0，再做正式计时。日志会显示enabled。若它为true，原有精度诊断会检查张量并同步；需单独评估其开销，不能把调试扫描计成kernel成本。

- `momentum.fused_hif8`：本步实际调用融合HiF8 producer的次数。
- `momentum.native_hif8`和`fallback:*`：实际原生路径与回退原因。
- `momentum.encode_transition`：新创建或从FP32迁移的state；若每步大量出现，应检查state是否被重建。
- `momentum.original`也会在HiF8首次迁移或warmup时出现，需结合transition及配置解释。
- 日志还保存shape、dtype、contiguous、numel/尾部、gamma/group/warmup、诊断开关、包版本和实际加载的producer库。

238纯producer对照的命令如下。每个shape两边固定同一张健康物理卡，保存三轮原始样本；物理卡1已获用户允许，物理卡0仍禁止。

```bash
python -m hif8_muon_dropin validate --physical-card 1 \
  --output runs/momentum_only_new_01 --only-momentum \
  --momentum-shapes 128,512 4096,2048 61440,2048
```

裸kernel用预分配输出，完整入口还包含元数据检查和输出分配，输出要求逐值相同。该模式不运行NS、通信或训练loss，不能当作整步验收。HiF8 kernel额外执行ln/exp、组内归约和精确除法，是否成为主要瓶颈需要这组同卡对照及设备trace，而不是先认定7.2倍开销合理。

### 2026-11-05：超大buffer与研究边界

用户确认的元素数为`125829120`和`62914560`，分别为983040和491520个128元素group；不存在尾部补零。新增一维/二维相同storage对照、完整入口/裸入口对照，以及先同步完成驱逐再开始host wall的独立计时：

```bash
python -m hif8_muon_dropin validate --physical-card 1 --only-momentum \
  --momentum-shapes 125829120 61440,2048 62914560 30720,2048 \
  --synchronized-wall --shared-layout-inputs --output runs/new_largeflat_check
```

这里的二维shape只用于相同元素数与连续storage的producer对照，不推断用户真实NS shape。该完整一维/二维轮次多次遇到同卡干扰或等待超时，**目前没有有效结果**；不使用已作废轮次的局部样本。

另有一轮独立编译模块中的裸producer有效对照。物理卡6、Ascend950PR_957b、128 GiB、CANN9.2、Torch/TorchNPU2.10，FP32梯度、gamma2.5、group128、m15；组视图为`(numel/128,128)`，不包含一维wrapper、NS、通信或整网。每组10预热、101样本×3轮，下面为三轮均值，单位ms。

| 元素数 | FP32 producer | 原HiF8，0ULP除法 | 实验HiF8，1ULP除法 |
| --- | ---: | ---: | ---: |
| 125829120 | 1.3744 | 4.5063 | 3.5661 |
| 62914560 | 0.6559 | 2.2539 | 1.7950 |

4201次调用逐次256 MiB同stream驱逐，无同卡干扰，含同步host wall、全部样本和源码/构建哈希：[原始研究记录](validation_data/div_probe_20261105.json)。1ULP仍保持FTZ关闭，raw HiF8约快20%–21%，但500步精度初筛失败，**未接入生产**。第500步参数相对L2：1ULP vs原0ULP为12.65%，1ULP vs原生codec为3.16%，原0ULP vs原生也达13.01%。这一固定梯度及周期翻转的合成轨迹放大量化分界差异，不是训练loss；原融合实现的失败同样保留，不能只挑新候选的错误或仅凭finite通过验收。

目前没有有效PipeUtilization硬件计数结果。不能仅凭这些时长断言ln/exp、除法、Vector带宽或HBM中的某一项是全部瓶颈。主线已转向[首轮Cube Gram重排与真实通信依赖](CUBE_COMPANDING_OPTIONS.md#5-cube候选把首轮gram提前不改gamma的含义)，而不是继续更换除法精度；零增时目标仍未达到。
