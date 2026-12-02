# 先看流水，再选择降低 companding 成本的方案

当前用户 A5 结果：第2个 Muon 实例 momentum 4.030→29.085 ms，wall 70.057→95.089 ms，新增量几乎全部暴露。238 的本地双 stream 原型也未达标。下列是研究候选，不是已经获得的加速结论。

2026-11-05更新：用户补充了真实MoE shape及step前全局clip=1，见第7节。优先验证不改变NS表达式的专家分组流水，再考虑第5节的首轮Gram重排；第6节保留真实通信依赖。逐元素gamma=2.5的正、逆幂不能直接换成普通GEMM；已有查表和旋转结果保留，不将它们当作成功替代方案。生产codec、CANN NS和FP32 master保持原实现。用户更正的大buffer规模是`125829120`和`62914560`，两者均128对齐；不存在尾部96元素的问题。

## 1. 先采完整训练流水

在原训练 Python/CANN 环境中，把原启动命令原样接到脚本后：

```bash
bash scripts/profile_training.sh --output /path/to/new_trace_fp32 -- \
  ORIGINAL_TRAIN_COMMAND ORIGINAL_ARGS
```

HiF8 组只切换原有 config，使用另一个新输出目录。采集应覆盖预热后的若干完整 iteration，包括 backward 尾部、梯度 AllReduce、两个 Muon 实例、AllToAll、NS 和参数/state写回。脚本不改变 dtype、后端、通信或训练工作目录；第一遍关闭硬件PMU，只采 task、HCCL 和 runtime API 时间戳。参数已核对238实际CANN9.2 `msprof --help`。[官方参数说明](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/920beta1/devaids/Profiling/atlasprofiling_16_0011.html)

这份trace用于诊断，正式耗时仍用关闭profiler后的同卡对照。当前没有来自用户A5的原始trace。238已采到一份可核验的本地实际Muon/CANN NS设备时间线，物理卡5、112 GiB、4个4096×2048矩阵、3步；不含HCCL或backward。

![真实设备时间线：原提前预取策略](validation_data/pipeline_hardware_timeline_20261104.svg)

3步动量kernel与NS matmul的时间交集占比分别是27.5%、0%、51.2%；不能将这个占比叫作被掩盖的延迟。4个动量kernel总长每步约1.28–1.31 ms，而第一个NS matmul距第一个动量启动约0.80–1.42 ms。图中的灰色NS准备也需要Vector，提前预取会与它争用资源；这轮没有硬件PMU，不能仅凭时间线把所有延迟归到某条指令或资源。

[设备任务原始区间、stream、计数及核验结果](validation_data/pipeline_hardware_timeline_20261104.json)包含12个动量producer和180个NS matmul，逐次主/旁路stream驱逐，未检测到同卡干扰。CANN26.2的设备事件没有旧版`cat=kernel`字段，最初的scope因此误报零kernel；该原记录保持不改。离线脚本改用`Ascend Hardware`进程及`Task Type`识别后核对完整3步和上述任务数，并保留原始trace/scope哈希。图表据实际设备时间戳绘制，没有补画理想流水。

据此增加独立`ns_ready`实验策略：等当前NS完成归一化和连续布局准备，再以event放行下一bucket动量。默认仍为原策略；它不改变NS算术、不新增FP32动量缓存，也尚未证明零增时。完整说明与最新计时见[MOMENTUM_OVERLAP.md](MOMENTUM_OVERLAP.md)。

重点看设备时间戳和stream：

- `momentum_easyasc_producer`/`momentum_easyasc_producer_vec` 是本包HiF8 kernel，`momentum_easyasc_fp32_producer`是自写FP32对照。
- 它们的下发前有无host空隙或同步；是否实际使用同一健康设备及同一输入规模。
- HiF8 kernel期间，HCCL是否在运行；NS的Gram及后两次乘加是否可并发。CPU上异步返回不代表设备重叠。
- “comm wait”仅是暴露的等待。需从trace测通信完整区间及它与量化的交集。
- 第一遍定位时间区间，第二遍再按目标SDK支持情况采PipeUtilization等指标，区分搬运、向量计算及资源争用。

轻量路径计数见[MOMENTUM_OVERLAP.md](MOMENTUM_OVERLAP.md)，可先确认有无回退、诊断扫描或反复state迁移。

## 2. 已检查的Vector方案：逆幂查表

当前gamma=2.5的编码已用平方根与乘法实现`sign(x)*|x|^2.5`，较重的是反量化后的`sign(z)*|z|^0.4`。原生约定先把`q*scale`舍入到BF16，随后转FP32计算逆幂。

**精确查表候选**：正数BF16只有32768种位编码（含非有限值），表中保存与原kernel同样的ln/exp计算结果。每个元素完成原BF16舍入后，根据其绝对值位编码查表，再恢复符号。表为128 KiB，按设备/codec复用，不保存整模型FP32动量。它保留原舍入位置；仍需NPU穷举有限BF16值和500步state比较证明逐值相同。表加载、UB占用增加及更小tile的成本必须计入kernel。

独立EasyASC原型及编译/验证入口位于[experimental](../hif8_muon_dropin/experimental/README.md)；未替换生产路径。下面是2026-11-04的实际950PR结果。

| 检查 | 结果 |
| --- | --- |
| NPU穷举32640个有限正BF16位型及对应负位型 | 共65280个，逆幂结果逐位相同；gather使用元素索引（shift=16） |
| 512×128、FP32输入、同初值、500步 | q、scale、BF16 NS输入在13个检查点全部逐值相同 |
| 61440×2048，原融合FP32裸入口 | NPU event 1.2777 ms；同步host wall 1.3194 ms |
| 同shape，原融合HiF8裸入口 | NPU event 4.4526 ms；同步host wall 4.4952 ms |
| 同shape，查表HiF8裸入口 | NPU event 4.4628 ms；同步host wall 4.4998 ms |

本轮固定物理卡1、Ascend950PR_957b、128 GiB，gamma=2.5、group=128、m=15、CANN9.2、Torch/TorchNPU2.10。每组10次预热、101样本×3轮，2054次调用及对应同stream256 MiB驱逐全部记录，未检测到同卡干扰。host wall从驱逐完成后开始，包含事件记录/等待。输入构造和数值参考均在NPU；先前触发位移CPU回退的探索轮没有作为这张表的依据。[原始记录与构建/源码哈希](validation_data/momentum_lookup_20261104.json)。

**查表保持了本轮原融合kernel的数值，但没有提速。** 它用gather替换ln/exp，同时将tile从120行减至32行，且仍有组内归约、精确除法和数据转换，不能据此断言ln/exp没有成本。这也没有解决原融合kernel与原生codec的既有精度差异，更不是A5训练loss验收。

**小表近似候选**：实数域中，对非负scale有

\[
\operatorname{sign}(qs)|qs|^{0.4}
=\operatorname{sign}(q)|q|^{0.4}s^{0.4}.
\]

q只有256种编码，可以查小表；scale的逆幂按组向量化计算，减少逐元素超越函数。它与`pow(BF16(qs),0.4)`不逐值等价，因为BF16舍入不能穿过乘法。BF16正规数舍入的这一项相对扰动经0.4次幂约为0.157%以内；该估计不覆盖非正规数/下溢，也不是NS、参数或loss误差界。必须单独做精度表。

这些方案主要降低Vector负担，并没有把非线性变成Cube矩阵乘法。

## 3. Cube路线：改变编码坐标，而不是把标量幂硬改成GEMM

Cube擅长矩阵乘加。构造对角矩阵或高维特征来实现逐元素幂，会增加构造、搬运和无效乘法，不能先验认定更快。

更值得试的是**块正交旋转后线性HiF8量化**。旋转缓解量化中的极端分量已有推理研究，例如[QuaRot](https://arxiv.org/abs/2404.00456)；这不证明它适合Muon动量。下面的NS结合方式是针对当前代码的数学推导。

取块对角正交矩阵R，`R Rᵀ=I`，保存`Z=M R`的HiF8表示，每步执行：

```text
FP32 gradient G
    ↓ Cube：G_R = G R
反量化旧Z → FP32更新Z → BF16 Nesterov U_R → 线性HiF8编码新Z
                                      ↓ 原来的BF16 AllToAll和CANN NS
                                  V_R = NS(U_R)
                                      ↓ Cube：V = V_R Rᵀ
                                  FP32 master更新
```

对当前使用Frobenius norm和矩阵多项式的NS，在实数、无量化、精确正交R下：

\[
\mathrm{NS}(U R)=\mathrm{NS}(U)R.
\]

因此理想算术下可在旋转坐标中更新动量、执行NS，最后反旋转。**BF16/FP32舍入以及HiF8量化后不保证逐值等价**。这不是gamma=2.5幂函数的实现替换，而是新的编码方案，不能静默载入旧q/scale checkpoint。

首个候选用`H64/8`加固定随机符号：系数±1/8可准确表示，量化group仍可用128（含两个旋转块）。对连续tensor，`G.reshape(-1,64) @ R64`即可做块变换，不必先全局转置分组；不连续时reshape产生的复制也必须计时。先用现有matmul验证，随后才决定是否写AIC/AIV融合。

[旋转参考代码](../hif8_muon_dropin/experimental/rotation_reference.py)提供旋转FP32／旋转HiF8两组，要求输入FP32且矩阵列数是64的倍数，使用调用方提供的原NS函数。它未接入现有通信或checkpoint，也未通过生产验收。

2026-11-04已补充NPU数值探索：物理卡7、Ascend950PR_957b、128 GiB，真实CANN NS，128×512连续500步。输入是带固定32倍离群位置、逐步变化的合成FP32梯度，五组共享同一序列、初值和FP32 master更新。下表为第500步相对原坐标融合FP32的L2误差，**不是训练loss**。

| 方案 | 动量误差 | NS更新误差 | 参数误差 |
| --- | ---: | ---: | ---: |
| 原坐标HiF8，gamma=2.5 | 3.646% | 3.886% | 3.225% |
| 原坐标线性HiF8，gamma=1 | 4.051% | 4.831% | 3.754% |
| 旋转FP32，不压缩 | 0.0000225% | 0.764% | 0.104% |
| 旋转后线性HiF8 | 13.603% | 12.027% | 10.488% |

FP32矩阵乘法检查`R Rᵀ`逐值等于I；但旋转FP32的BF16 NS仍产生舍入变化。**这版旋转线性HiF8的长期误差比原幂companding大，不能替换生产路径。** 这不证明所有旋转/定标都不可行，也不能把数学等变性说成量化后等价。512×128和4096×2048另检查3步，均有限。[2896次调用、逐次驱逐、全部数值及源码哈希](validation_data/rotation_reference_20261104.json)。没有同卡干扰；A5训练loss、通信和融合性能均未验收。

必须包括的成本：两次旋转、dtype转换、布局复制、临时显存、动态定标、全部q写回及master更新。不能靠恢复整模型FP32缓存换吞吐。理想融合点是Cube输出直接在片上进入动量更新/量化，以及反旋转与FP32参数更新；当前仅有独立数学参考，未实现这两个融合kernel。Master继续保持FP32。

## 4. 如何判断值得继续

| 对照 | 目的 |
| --- | --- |
| 原融合FP32 vs 原融合HiF8 gamma2.5 | 当前公平基线，保留失败结果 |
| 原HiF8 vs 精确BF16查表 | 逐值检查Nesterov、q、scale及500步参数；数学应保持原语义 |
| 原HiF8 vs 小表近似 | 分离新的舍入变化，测矩阵、参数、loss误差 |
| 原FP32 vs 旋转FP32（不量化） | 分离旋转算术和BF16 NS舍入的影响 |
| 旋转FP32 vs 旋转HiF8 | 单独看新坐标中的量化损失 |
| 各方案完整Muon/iteration | 同NS、同通信、同卡，含所有转换和尾部；目标零增时 |

用户真实数据不可访问，最终loss仍需用户A5训练验证。查表和旋转候选均不能用旧950PR结果、论文推理精度或CPU模拟结果代替验收。

## 5. Cube候选：把首轮Gram提前，不改gamma的含义

`sign(x)*abs(x)^2.5`是逐元素非线性。固定权重GEMM对输入是线性的，不能直接实现它；有限次乘加也不能在连续区间上精确表示分数次幂。用对角矩阵做逐元素乘法仍需构造/搬运对角数据，还没有消掉开方或逆幂。HiF8只有有限编码可查表，但索引和选取仍不是普通稠密GEMM。

更有用的数学恒等式来自NS首轮。先按原NS将输入转成短边在前的矩阵`U∈R^(r×s)`，沿长轴分块：

\[
U=[U_0,U_1,\ldots],\quad d=\|U\|_F+\epsilon,
\qquad A_0=(U/d)(U/d)^T=\frac{\sum_j U_jU_j^T}{d^2}.
\]

所以在实数算术下，首轮Gram的Cube计算不必等待全矩阵的norm及归一化。若能逐块交付U，可先算未归一化的部分Gram，等d就绪后再定标。后四轮NS继续使用现有CANN算子。**这里提前的是Cube消费，不是把companding非线性变成了矩阵乘法。**

以下仅表示候选依赖，不是已经采到的硬件流水：

```mermaid
flowchart LR
  G[已完成归约、unscale及clip的梯度块] --> V[Vector：旧动量反量化、更新、生成BF16 U块]
  V --> C[Cube：累计未归一化的首轮Gram]
  V --> Q[Vector：将同一新动量companding并量化保存]
  V --> N[原来的norm及归一化]
  C --> A[用d²定标首轮Gram]
  N --> A
  A --> NS[现有CANN NS乘加与后续四轮]
  NS --> W[FP32 master更新]
```

两个实现前提目前未完成：

- 当前producer要等整个kernel结束才释放NS输入。需要AIC/AIV在tile粒度交接，或独立chunk任务及有界缓冲；仅添加第二条stream不能使Cube读取尚未完成的输出。
- BF16的`round(U/d)`与`round((U Uᵀ)/d²)`不等价。还要保留原norm/epsilon语义；分块sum-of-squares、极端幅值下未归一化Gram的溢出风险，都需单独验证。

[首轮Gram数值参考](../hif8_muon_dropin/experimental/gram_reference.py)只改第一轮Gram；归一化后的X、后续15次中的其余14次matmul表达式、系数及FP32 master语义不变。参考用FP32拷贝和FP32部分Gram来检查舍入可行性，不代表目标融合kernel的临时显存或耗时；它当前也没有提前启动Cube、分块HCCL或融合norm。

2026-11-05首轮NPU检查固定物理卡5、Ascend950PR_957b、112 GiB，CANN9.2、Torch/TorchNPU2.10，HF32关闭。shape为128×512、512×128、2×128×512；每种包含0、0.001、1、1000倍幅值，并保留32倍离群位置。所有数值构造和参考都在NPU，470次调用逐次完整256 MiB驱逐，无同卡干扰。

| 检查 | 重排首轮Gram相对原CANN NS |
| --- | ---: |
| 原归一化后的X | 全部逐值相同 |
| 非零输入，五轮NS输出相对L2 | 0.2235%–0.2981% |
| 零输入 | 全部逐值相同 |
| 全矩阵FP32 Gram／长轴128列分块累加 | 两种路径相对基线均落在上述误差范围 |
| 500步FP32 master轨迹 | 扩展轮次因占用或干扰结束，尚无有效结果 |
| 融合后的耗时／用户A5训练loss | 未验证 |

[初次数值、逐阶段差异和设备记录](validation_data/first_gram_20261105.json)；[与该轮哈希匹配的初版验证脚本](validation_data/first_gram_20261105_sources.json)。后续脚本新增500步检查，不能把这份旧12组结果说成500步通过。0.5%的NS输出初筛通过，不代表长期参数误差、A5 loss或零增时验收通过。

## 6. 真实通信可隐藏哪一部分

现有plain Muon的依赖如下。`M`是保存的动量，`U`是送入NS的Nesterov输入，两者不同：

```text
梯度最终就绪
  → M_new = beta * decode(q_old, scale_old) + G
  → U = BF16(G + beta * M_new)
  → 原BF16 AllToAll → 恢复矩阵/可能的TP gather → norm → CANN NS
  → FP32 master更新

M_new → companding → quantize → 保存(q_new, scale_new)
```

量化保存这条支路不决定本步NS结果，理论上可以与AllToAll/NS并行。**旧动量反量化和生成U则是本块AllToAll的前置依赖，不能被它自己的AllToAll隐藏。** 当前融合producer将两条支路合在一个kernel里，AllToAll启动仍需等量化写回结束；已有`overlap_momentum`只是在另一个bucket的通信/NS旁运行整个producer，且实测未达到零增时。

将新动量写到完整FP32暂存后再异步编码，会破坏本项目的省显存目标。仅动量state的字节账如下，不含两边已有的BF16 U、FP32 master和梯度：

| 元素数 | FP32动量 | HiF8 q + FP32 scale，group128 | 若另存一份完整FP32 M_new |
| --- | ---: | ---: | ---: |
| 125829120 | 480 MiB | 123.75 MiB | 合计603.75 MiB |
| 62914560 | 240 MiB | 61.875 MiB | 合计301.875 MiB |

因此候选要使用片上tile或固定上限的环形暂存，不能缓存整模型FP32动量。Cube部分Gram也要计入：假设短边r=2048时一份FP32 Gram为16 MiB，r=6144时为144 MiB；这两个尺寸只是此前缺少NS shape时的成本示例，不适用于第7节用户给出的实际专家矩阵。多份部分结果、跨chunk反复写读都可能吃掉收益。现已获得NS shape，专家分组及实际Gram成本见第7节；真实通信的本地分片边界仍需以运行时dist_metas及split为准。

实际接入按以下顺序开展：

1. **矩阵/块内交接**：确认NS shape后，让U先交给通信或首轮Cube，再完成同一M_new的量化保存。保持旧q的生命周期，下一步/checkpoint前等待所有新q和scale写回。完整step计时包括尾部等待。
2. **梯度bucket就绪后提前生产**：若训练框架提供“该bucket梯度已经归约且最终可用”的事件，就在后续bucket的backward/梯度通信期间处理它。普通optimizer.step在backward后才调用，单改step无法获得这个窗口；叶子梯度累积完成也不等于AllReduce完成。
3. **全局clip/unscale约束**：用户已确认optimizer.step前执行全局梯度裁剪，max_norm=1。全部梯度norm及裁剪系数就绪前不能按未裁剪G更新动量。旧动量反量化本身可提前，但只能保存有界数量，不能用完整FP32缓存掩盖成本；还会与clip的Vector工作争用资源。
4. **AllToAll到首轮Gram**：普通异步Work只提供整次调用完成依赖，不能读取部分到达的数据。需要跨rank一致的chunk划分和collective顺序，或经核验可适配的通算融合接口；不能把普通GEMM加async_op标作完成了通算融合。Gram的两个操作数来自同一收到的U，不能把需要本地独立右矩阵的通算算子直接当成等价接口。

目前只压缩本地保存的M，AllToAll仍发送BF16 U，**通信字节数没有因HiF8动量而下降**。若改成发送HiF8 U，那是另一个NS输入量化方案，需要独立精度和loss验证，不能复用本地momentum压缩的结论。

238的CANN9.2隔离环境尚无有效双卡HCCL结果；之前的拓扑失败不能算作当前环境已复现，等待配对空闲超时也不能算作通信功能失败。现有本地trace只能证明动量与Cube时间上有交集，不能证明与真实HCCL互相隐藏。最终选择必须看同卡、同NS、同通信的完整step/iteration及峰值显存，目标仍为零增时。

## 7. 用户确认的48专家布局与全局裁剪屏障

2026-11-05用户补充：`62914560`恢复为`(48,512,2560)`；`125829120`恢复为`(48,2560,1024)`。两者元素数核对一致。按提供的NS实现，norm与转置都只作用于最后两维，前导48维是48个互相独立的NS矩阵，不能将它折成一张巨大的二维矩阵。

| 元素数 | NS输入shape | NS内部短边在前的shape | 单专家FP32 Gram | 整批FP32 Gram | 单专家FP32动量 |
| --- | --- | --- | ---: | ---: | ---: |
| 62914560 | 48×512×2560 | 48×512×2560 | 1 MiB | 48 MiB | 5 MiB |
| 125829120 | 48×2560×1024 | 48×1024×2560 | 4 MiB | 192 MiB | 10 MiB |

这些是按shape计算的张量字节数，不是实测workspace或耗时。单个专家均128对齐；当前`pertoken/group128`量化group不会跨专家边界，所以按整专家分组可保留原q/scale分组。若切换`pertensor`，scale依赖整个tensor的amax，不能直接用各专家独立的scale替代。

用户同时确认**先全局clip-grad=1，再optimizer.step**。这意味着：

- 不能在后续backward或梯度通信尚未完成时，直接拿局部原始梯度更新动量。按常见L2裁剪，`G=c*G_raw`且`c=min(1,1/(global_norm+eps))`；应以训练框架实际得到的系数为准。
- 全局裁剪与NS自己的norm不同。裁剪在原训练参数集合上统一进行；NS继续逐专家求矩阵norm。不能把全局clip改成每专家clip。
- 当前可保持训练接口的起点是“裁剪已完成”事件：其后让专家组k的NS Cube与组k+1的动量Vector交叠。要提前到backward侧，需要额外框架接入及对旧动量预解码的有界暂存，不再视为现有optimizer.step自动拥有的窗口。

因此先验证**不移动NS舍入位置**的专家分组，而不直接启用首轮Gram重排。首组候选每组8专家，48专家拆成6组；后续可按同卡结果扫描4/8/12等分组大小。实数算术下每个专家的NS、learning-rate缩放和master更新不变；CANN选择不同batch kernel仍可能有舍入差异，必须记录参数误差。同batch的串行与双stream版本则要求逐值相同。

```text
backward / 梯度通信 → 全局norm与clip(max_norm=1) → clipped G全部就绪

Vector producer:  [专家组0动量与HiF8保存] [专家组1动量与HiF8保存] [专家组2…]
NS Cube:                              [专家组0 NS]          [专家组1 NS] …
master FP32:                                      [组0更新]          [组1更新] …
```

这只是依赖示意，不是实测trace。现有fused producer每组仍包含旧状态反量化、更新、生成U及新q/scale保存；首组成本仍会暴露，NS内的norm/contiguous/epilogue仍使用Vector，组间调用和资源争用也可能抵消收益。不得只看两条stream的时间交集。

[独立本地MoE对照脚本](../hif8_muon_dropin/experimental/moe_pipeline_check.py)使用实际交付的Muon类、现有FP32/HiF8 producer及同一CANN NS。先统一构造并裁剪合成FP32梯度，每组共享相同storage；计时从共同裁剪完成后开始。默认对比：

- 完整48专家整批FP32与HiF8；整批FP32保留为主基线。
- 8专家一组的FP32串行及NS准备门控流水，用来识别分组本身的代价。
- 8专家一组的HiF8串行、提前预取和NS准备门控流水。

该脚本没有额外FP32动量缓存。正式测量包括完整本地step、全部状态写回和流水尾部，每次调用前在主/旁路stream各执行完整256 MiB驱逐，驱逐排除在两种计时之外；保存同卡身份、哈希及101样本×3轮。脚本同时保留较小48专家shape的500步检查入口，真实大shape先检查3步。它不含HCCL或backward，不能作为通算融合或真实loss验收；当前也未接入生产配置。

真实AllToAll接入仍须依据各rank的`gbuf_local/param_ranges/ns_input_range`及原split重建专家组发送、接收边界。不能按本地一维buffer机械切8等份就认为收到了完整专家。所有rank需采用一致的collective序列，包括无本地专家的空分片；TP gather、裁剪屏障和下一步/checkpoint前state提交依赖均保留。先确认本地专家流水能带来净收益，再接这段通信，避免同时改变NS计算与通信路由而无法归因。

### 首个真实shape的同卡结果

48×512×2560已完成一轮有效检查和计时：物理卡1、Ascend950PR_957b、128 GiB，隔离CANN9.2、Torch/TorchNPU2.10，FP32梯度/master、gamma2.5、group128、m15。七个方案从同一零动量和参数开始，用同一份合成裁剪后梯度。3步时，各后端内整批/分组的momentum state、参数以及同batch串行/流水参数全部逐值相同。**这不是500步或A5训练loss验收。**

| 本地完整Muon.step方案 | NPU event，ms | 同步host wall，ms | 相对整批FP32 |
| --- | ---: | ---: | ---: |
| FP32，整批48专家 | 4.5839 | 4.6373 | 1.0000× |
| HiF8，整批48专家 | 6.1825 | 6.2386 | 1.3487× |
| FP32，8专家一组，串行 | 4.6141 | 4.6805 | 1.0066× |
| FP32，8专家一组，NS准备门控 | 4.6249 | 4.6767 | 1.0090× |
| HiF8，8专家一组，串行 | 6.3835 | 6.4733 | 1.3926× |
| HiF8，8专家一组，提前预取 | 6.2611 | 6.3363 | 1.3659× |
| HiF8，8专家一组，NS准备门控 | 6.1712 | 6.2231 | 1.3463× |

每组10预热、101样本×3轮，合计2557次调用与主stream驱逐配对，旁路stream另逐次完整驱逐，无同卡干扰。准备/恢复及驱逐排除在计时之外，host wall在驱逐同步完成后开始，包含事件与等待。FP32/HiF8的持久动量state分别为240 MiB、61.875 MiB；验证脚本同时保留多个方案的副本，所以整个验证进程的峰值显存不能当训练峰值。

**8专家流水没有达到零增时。** 门控版仅比整批HiF8少约0.011 ms，相对整批FP32仍增加约1.587 ms（34.6%），不能把它称为已隐藏量化。该轮不含真实HCCL。[原始样本、clip数值、逐值检查、设备和源码哈希](validation_data/moe_e8_512_2560_20261105.json)。第二个实际shape和500步小shape检查仍需独立有效窗口；不使用占用或干扰轮次作结果。

### 下一候选的接口约束：复用已消费的梯度

当前整组producer要等q/scale全部写回才释放U，因此单纯把expert batch拆小仍未拆掉这条依赖。可研究将其分为“旧q反量化＋动量更新＋生成U”和“新动量编码保存”，后者与**同一组**AllToAll/NS并行。若完整暂存M_new会超出显存目标；另一个可选存放位置是本步已经消费完的FP32 grad buffer。

此方案会改写optimizer.step后的grad，改变原调用约定，**尚未启用，也未取得训练侧允许**。需要确认step后不会再读取该梯度，且下次backward前一定zero_grad/重写。即使允许，它还会增加M_new的一次FP32写回和一次编码读取：两个实际buffer分别约480 MiB、960 MiB额外HBM流量。该成本及对NS的争用必须计入正式step，不能因为没有新申请缓存就当作免费。当前只提出可审阅的接口与代价，生产路径保持原状。
