# INT16 补偿与输入一致性：本轮定位结果

日期：2026-11-09。**输入一致性已通过，INT16补偿确实生效；仍不能宣布训练精度无损。**

本报告补充 [最小模型说明](README_CN.md)，不修改 `origin_code` 中的优化器，也不启用生产 master 融合。模型为32→32→8的tanh网络，共1280参数；lr=0.002、weight decay=0.01、FP32 momentum=0.95、全局clip=1、NS五轮。每张权重独立定标，target_amax=15、history=16、interval=10。

## 1. 输入是否一致

这次完整检查了三组实验，每组2000步、五个对照分支：

- 各分支从同一份未量化权重初始化，初始前向 q 逐项相同。
- 每个 step 把同一个 FP32 batch/target 张量交给所有分支，训练调用后检查它们未被修改；每组10000次检查通过。
- 两份独立 FP32 master 基线的 loss、master、q、scale、FP32 momentum 和 amax history，2000步均逐项相同。
- 增加“模拟 BF16 checkpoint → FP32 master”实验：压缩后的初始 master 与 FP32 基线也逐位相同，初始相对L2和最大绝对误差均为0。

**因此这次复测排除了外部输入、初始 q 和重复运行差异。** 后续梯度由各自的当前计算权重产生，允许分化；不能把闭环训练改成强制共享梯度，再用相同 loss 宣布通过。

FP32随机初值还有一项需要区分：同一份源权重经过压缩后，重建值相对原始FP32约有 `4.06e-7` 的相对L2误差。为隔离它，另建一个 FP32 master 分支，初始值直接取 `merge(q,rho,s)`，随后不再压缩。它与压缩分支的初始 master 精确一致。这个额外对照没有替换原始 FP32 基线。

## 2. INT16 补偿有没有真正参与

实际路径见 [model.py](model.py) 的 `_commit`：

```text
旧 q / INT16 rho / 旧 scale
        ↓ merge，输出FP32
旧 master → FP32 weight decay → FP32 add(NS update)
        ↓ split
新 q / INT16 rho / 新 scale → 下一步
```

每步都读取旧 rho，再写回新 rho。master重建及更新没有降为BF16；BF16只用于两组共同的NS计算。

前向使用 `decode(q)/s`，不加 rho，符合当前方案。**FP32 master 基线的前向也使用相同的 HiF8 q 精度**；不能仅用“前向是8bit”解释两组差异。

独立检查包括：

| 检查 | 结果 |
| --- | --- |
| 原生HiF8转换与最近舍入黄金向量 | 逐项相同 |
| 从126个正有限码点独立推导双侧gap | 与实现相同 |
| 用完整码点表搜索最近邻，检查2016个带符号样例 | 与实现相同 |
| scale=64时，9792个可覆盖非零区间的BF16值往返 | 逐位相同 |
| 训练时单次split后的局部重建误差 | 相对L2约 `4e-7` |
| 强制把rho清零的负对照 | loss明显停滞，见下表 |

格式v1的零码点缺陷仍保留并单独报告：极小值若量化到q=0，rho也为0。不能把上述BF16非零区间结果表述为全域BF16无损。本次定位到的分歧元素在正常非零区间，不靠这个缺陷解释。

## 3. 完整2000步结果

三组均在10122登录环境、**同一物理卡5**上建立独立的完整对照；每一行内所有分支使用相同数据和NS。没有把不同环境的数据拼成一组对照。

| NS / 初值来源 | FP32 master验证MSE | HiF8＋INT16验证MSE | 清零rho验证MSE | INT16相对FP32最终差异 |
| --- | --- | --- | --- | --- |
| 参考NS / FP32随机初值 | 0.0059663183 | 0.0058885529 | 0.2658863664 | 低1.303% |
| CANN scale-add NS / FP32随机初值 | 0.0060844561 | 0.0046224464 | 0.2660407722 | 低24.029% |
| CANN scale-add NS / 模拟BF16 checkpoint初值 | 0.0061437013 | 0.0051143644 | 0.2658411264 | 低16.754% |

这里“更低”只是该种子、该小模型的结果，**不是精度无损或通用改善的证明**。不能只挑最终loss看起来接近的时刻：

| 实验 | 全程训练loss相对原始FP32基线的最大差异 | 相同重建初始master对照：最终验证差异 | 相同重建初始master对照：全程训练loss最大差异 |
| --- | --- | --- | --- |
| 参考NS / FP32随机初值 | 28.417% | 0.0328% | 旧版该次报告未记录此聚合项 |
| CANN NS / FP32随机初值 | 34.186% | 12.055% | 25.150% |
| CANN NS / BF16初值 | 27.999% | 16.754% | 27.999% |

相同重建初始master对照的全程平均相对训练loss差异，两个CANN实验分别为4.150%和4.334%。这些指标在NPU计算；图表只呈现保存的数值。

**所以：补偿有效，但“有补偿”不等于“每步与FP32完全相同”。原先5.956%是10118旧环境、旧参考NS实验的观测值，不能当成该方案固定会增加的loss比例。** 新环境不能直接用来声称修复了旧环境结果。

## 4. 第一处差异在哪里

### CANN NS、FP32随机初值：第44步

此步两组的Nesterov输入、BF16 NS输入和NS输出都完全相同，scale也相同。更新后，第二层第10号元素出现第一个q分歧：

| 内容 | FP32 master分支 | INT16分支 |
| --- | --- | --- |
| 更新后的FP32值，编码前 | `-0.022460902109742165` | `-0.02246096171438694` |
| 两个HiF8值之间的中点 | `-0.0224609375` | 同一个中点 |
| 原生q字节 | `155` | `156` |
| 下一步前向用的 `decode(q)/s` | `-0.021484375` | `-0.0234375` |
| scale | `32` | `32` |

两个master值仅相差约 `5.96e-8`，却在中点两侧，最近舍入选择不同码点。此时INT16局部重建相对L2仍为 `3.94e-7`，并没有突然变成百分之几。

第45步，同一批数据读到不同q，随后观测到：

| 阶段 | INT16相对FP32分支的相对L2差异 |
| --- | --- |
| FP32 Nesterov输入 | 0.01375% |
| 转成BF16的NS输入 | 0.05599% |
| NS输出更新方向 | 1.62714% |

这是已观测到的分化链条；不能据此把所有偏差单独归责于CANN算子或BF16转换。参考NS也出现同类链条，首个q分歧在第11步。

### CANN NS、BF16初值：第8步

这组初始 master 已逐位相同，仍在第8步出现第一个q分歧、第9步出现loss/NS分歧。发生在首次10步scale刷新之前；分歧时两组scale仍相同。因此**仅对齐初值或提前离线转换，不能保证后续轨迹相同**。

原因在于每步更新后的 master 是FP32值，INT16残差并不能逐位保存所有FP32数。微小舍入误差可能跨越后续HiF8编码的边界；q一旦不同，下一步的梯度和NS更新方向便可能分化。

```mermaid
flowchart LR
    A[相同原始权重与训练数据] --> B[FP32 master与压缩master存在微小数值差]
    B --> C[落在HiF8舍入中点两侧]
    C --> D[下一步q不同]
    D --> E[前向与梯度分化]
    E --> F[NS更新方向分化]
    F --> G[后续训练轨迹不同]
```

## 5. 当前结论与剩余边界

已确认：输入一致，INT16读写和FP32重建接通；独立格式审计及无补偿负对照有效。已定位到微小master误差跨越q舍入边界、随后进入梯度/NS反馈的具体元素。

尚不能确认：真实整网的loss影响、跨种子的统计结论、原生HiF8 GEMM与反向量化的影响，以及融合master算子能否不增加iteration耗时。这个模型把HiF8 q解码成FP32做普通前向matmul，仍是权重精度模拟；NS确实调用了官方CANN融合算子。没有用重建master做前向来缩小偏差，也没有修改格式、舍入规则或验收阈值。

此前算法说明的T6是不同的AdamW/高精度更新及重建权重前向harness，其“不可区分”数字不能直接替代这里的Muon＋q-only闭环结果。后续应按实际训练的量化入口、NS、初始化来源和学习率验证，不能先宣称方案无损，再仅用master往返误差支撑它。

<a id="t6-comparison"></a>

### 2026-11-10补充：是否因为模型小，以及与原T6的关系

当前数据支持“这组模型＋Muon＋q-only前向对微扰的数值轨迹敏感”，尚不能把原因归结为模型规模。一次初值重建后就一直保存FP32的`init_only`对照，也会分化：CANN/FP32初值实验最终验证MSE为0.0052560633，原始FP32基线为0.0060844561。它不是后续持续压缩的结果，说明很小的初始扰动本身也能改变该配置的轨迹；不能进一步推出“大模型就会无事”或“模型质量一定不稳定”。

原文 [IMPLEMENTATION_CN.md](../../IMPLEMENTATION_CN.md) 的T6与当前实验存在以下差异：

| 项目 | 原T6 | 当前最小模型 |
| --- | --- | --- |
| INT16组前向权重 | `quant_dequant`已merge rho，`Pf=p.float()`读重建值 | 只读`decode(q)/s`，rho仅供optimizer重建 |
| HiF8单独组前向权重 | `q/s`；与INT16组的前向精度不同 | 各组均使用HiF8码点，前向精度口径相同 |
| 优化器 | AdamW；示例无显式weight decay | Muon；weight decay=0.01、clip=1 |
| 算术 | 前向/梯度FP32；M/V和更新FP64 | 前向/梯度FP32码点模拟；momentum/更新FP32、NS BF16 |
| 模型与数据 | 128→256→32，4096样本，batch256随机采样 | 32→32→8，512训练样本，batch32固定批次循环 |
| scale | 每次store依据当前权重重新选取 | history=16、interval=10的delayed scaling |
| 参照和判据 | FP64存储参照，跨3个seed×2个lr统计，含`dev`比值 | FP32 master参照及重复运行控制，当前单seed；比值判据未套用 |

关键证据缺口是：原T6同时改变了master存储和前向权重精度，不能把全部收益都归于“相同HiF8前向下只改变master保存方式”。原T6的小误差结论不能直接外推到目标q-only路径；当前结果也不是对原T6同口径历史数据的反证。原文的“不可区分”应写明测试设置。

若继续区分这些因素，应先做桥接对照，而非先扩大模型或改验收阈值：

1. 原T6严格复现单列，保持其前向、FP64参照/状态、初始化、采样与6组超参。若改用FP32算术，必须标为改编实验，不能称严格复现。
2. 固定一个模型、数据顺序和优化器，在FP32 master/INT16两组内仅切换“重建权重前向”和“q-only前向”；每种前向口径都保留自己的FP32基线。
3. 在同一前向口径下比较AdamW和Muon各自的存储差异，不用不同优化器的绝对loss或相同数值lr直接归因。
4. 最后单独扫描模型规模和多个seed，保留长宽比、初始化尺度与明确的学习率规则；同时保留FP32微扰控制，比较完整曲线和最终质量。

以上是待执行的验证安排，本次没有新增NPU运行，也没有把原文历史表格标记为已复现。

离线转换仍是可选加载方式。它与启动时转换调用同样的split，不会消除每步重新编码的有限精度误差。

## 6. 环境、代码与复现

入口为 `ssh -p 10122 huawei@123.60.114.238`，hostname=`huawei`。它与10118的hostname、目录和设备枚举不同，按独立登录环境记录；不据公网IP推断物理映射。

- 工作区：`/data/g84409744/hif8_master_diagnosis_10122`。
- 正式三组：同一物理卡5，工具报告Ascend950PR、HBM 131072 MB，runtime名 `Ascend950PR_9579`、28 Cube / 56 Vector cores、L2 128 MB。
- Python3.12，torch `2.10.0+cpu`＋torch_npu `2.10.0.post4`；数值实际在NPU执行，HF32关闭。
- 参考NS实验使用系统CANN 9.2.0-beta.2；CANN NS实验使用私有官方9.2.0＋`cann_ops_nn` 1.0.1，真实非单位alpha/beta探针通过。
- 官方包只解包到私有目录，NN host bridge在本机编译；系统CANN链接仍指向9.2.0-beta.2，未切换系统安装、驱动或用户profile。
- CANN报告记录实际加载的 `libruntime.so`、`libascendcl.so`、`libopapi_nn.so` 路径及哈希，均来自私有sdk920。
- 三组正式报告均 `complete=true`、无其他进程干扰；调用/256MiB flush分别为10102、10104、10104次，逐项配对。每个调用前同stream清理，未记录耗时。
- 卡7和卡1被其他任务干扰的尝试已作废；没有使用其中的长跑数据充当正式结果。

这些仍是950PR当前环境的证据，不能代替训练端A5＋torch/torch_npu 2.12验收。

源码：[诊断入口](diagnose_compensation.py)、[模型](model.py)、[格式参考](codec.py)、[纯解包准备脚本](evidence_10122/setup/prepare_sdk920.py)。准备脚本针对本轮Linux x86_64官方包；其他架构/版本应使用匹配包，并在目标机器重新构建host bridge，不能复制旧 `.so`。

本轮CANN复现命令，输出目录需更换为空目录，运行前确认卡5仍可用：

```bash
cd /data/g84409744/hif8_master_diagnosis_10122
source env920.sh
venv/bin/python examples/master_weight_minimal/diagnose_compensation.py \
  --physical-card 5 --steps 2000 --trace-steps 64 \
  --backends cann_scaled --initial-source fp32_random \
  --output /data/g84409744/hif8_master_diagnosis_10122/evidence/new_fp32_run

# 仅模拟BF16 checkpoint的初始值；后续master合并与更新仍为FP32。
venv/bin/python examples/master_weight_minimal/diagnose_compensation.py \
  --physical-card 5 --steps 2000 --trace-steps 64 \
  --backends cann_scaled --initial-source bf16_checkpoint \
  --output /data/g84409744/hif8_master_diagnosis_10122/evidence/new_bf16_run
```

原始报告：

- [参考NS / FP32初值](evidence_10122/reference2000_card5_v1/result.json)。
- [CANN NS / FP32初值](evidence_10122/cann920_fp32init_2000_card5_v1/result.json)、[逐步loss](evidence_10122/cann920_fp32init_2000_card5_v1/cann_scaled_loss.csv)。
- [CANN NS / BF16初值](evidence_10122/cann920_bf16init_2000_card5_v1/result.json)、[逐步loss](evidence_10122/cann920_bf16init_2000_card5_v1/cann_scaled_loss.csv)。

报告同目录的 `sources/` 保留各次实际运行源码，不能用后来更新的脚本覆盖旧证据。

![CANN NS与FP32随机初值的闭环结果](evidence_10122/cann920_fp32init_2000_card5_v1/diagnosis_loss.png)

![CANN NS与BF16 checkpoint初值的闭环结果](evidence_10122/cann920_bf16init_2000_card5_v1/diagnosis_loss.png)
