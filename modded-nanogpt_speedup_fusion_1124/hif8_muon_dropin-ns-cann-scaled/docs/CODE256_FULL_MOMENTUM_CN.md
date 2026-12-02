# Code256 与之前完整动量融合版的区别

> **历史记录（11 月 19 日）。** 当前 1118 动量使用 [官方量化接入](CODE256_NATIVE_QUANT_CN.md)。下文计时和调用示例记录旧实验。

用户当前配置：`gamma=3、group_size=128、动量 dst_type_max=224`，FP32 输入，Nesterov；NS 使用原来的 CANN BF16 scale-add，通信为普通 Muon 的 AllToAll。模型前向的 15、梯度的 224 与此处动量参数分开。

## 之前为什么能快

最早的 [momentum_easyasc_producer](../hif8_muon_dropin/kernels/muon_producer.py) 已采用完整动量融合；后来的 [Gamma3Momentum.update_](../hif8_muon_dropin/experimental/gamma3_runtime.py) 也保留了这个范围：

```text
旧 q + scale ── 解码、逆 companding ── FP32 动量更新 ─┬─ BF16 Nesterov 输出 → 原 AllToAll / NS
                                                   └─ companding、量化 → 原地写回 q + scale
                    上面整段由一个 EasyASC kernel 完成
```

NS 的归一化、协方差和矩阵乘法没有放进这个 kernel。主权重更新也在外面。

这不只是减少函数调用。FP32 动量不再在反量化、更新、立方、量化之间多次写回显存；q/scale 直接写到原有状态。相比 FP32 状态，它还减少了状态读写字节数。Vector 计算仍然存在，减少显存往返和算子下发后，总耗时才有机会降低。

完整融合的结构相同，不代表各算法、各 shape 都加速；早期 gamma2.5 在大 buffer 上曾明显慢于 FP32。下面重新用当前 m=224 在同卡比较，避免沿用旧配置的加速比。

当前 [Code256QDQ](../hif8_muon_dropin/experimental/gamma3_code256.py) 只分别融合了编码和解码：

```text
旧 q + scale → Torch 按组 pow → 融合解码 → 显存中的 FP32 v
→ Torch v.mul_(beta).add_(g) → Torch Nesterov / BF16 转换
→ 融合编码 → 新 q/scale → 复制回旧状态
```

| 操作 | 原完整 gamma3 producer | 目前 split Code256 | 本轮完整 Code256 producer |
| --- | --- | --- | --- |
| 反量化与逆 companding | 主 kernel 内 | 独立解码 kernel，返回 FP32 临时量 | 主 kernel 内 |
| 动量更新、BF16 Nesterov 输出 | 主 kernel 内 | Torch 独立运算 | 主 kernel 内 |
| companding、定标、量化 | 主 kernel 内 | 独立量化 kernel | 主 kernel 内 |
| 状态写回 | 原地 | 返回新 q/scale，调用方保存或复制 | 原地 |
| 每组 scale 立方根 | 无独立 pow | Torch FP32 pow | 保留相同 Torch FP32 pow |
| 解码数值 | 先 BF16 anti-quant，再 BF16 位型查表 | FP32 `root_table[q] * pow(scale, 1/3)` | 与 split Code256 相同 |

因此，“换成更小的 Code256 查表”与“完整 producer 融合”是两个不同改动。只替换 `quantize_hif8_momentum` / `dequantize_hif8_momentum`，不能获得完整 producer 的融合范围。

## 数值约定

旧 `cube_lut` 在反量化后有一次 BF16 舍入；Code256 用 FP32 根码本乘 FP32 scale 根，去掉了这个中间舍入。两者不能当作完全相同的算法，也不能直接共用旧版 m=15 的测时结果来推断现在 m=224 的性能。

本轮新增 [Code256Momentum](../hif8_muon_dropin/experimental/code256_momentum.py) 与 [kernel 生成器](../hif8_muon_dropin/experimental/code256_momentum_kernel.py)。它使用训练侧**原有的 256 项 NPU FP32 根码表**；更新前仍执行同样的 TorchNPU `scale.pow(1/3)`，随后一个主 kernel 完成查表、动量更新、Nesterov、立方、BF16 pre-quant、原生 HiF8 cast 和原地写回。没有用 `ln/exp` 近似替换 FP32 pow。

所以这个新接口的完整调用是“按组 pow + 一个主 kernel”，不能写成“全部只发一个 kernel”。NS、AllToAll、clip、FP32 master 更新都不变。

## 同卡完整动量对照

2026-11-19，238 **物理卡6**，运行时报告 `Ascend950PR_957b`、28 Cube / 56 Vector、L2 112 MiB；npu-smi HBM 总量 131072 MB。板卡工具的 NPU Name 字段报告9579，原始设备映射和两种工具输出保留，不按名称推断跨卡可比性。以下所有对照固定同一张物理卡，CANN9.2、Torch / TorchNPU2.10。

配置为 gamma3、m224、beta0.95、合成 FP32 输入，单位 ms。计时边界是完整动量阶段：旧状态解码、动量更新、BF16 Nesterov 输出、新状态保存；**不含 NS / AllToAll / master 更新**。三轮各10次预热、31个有效样本，逐样本交错并轮换方案顺序，均值取全部93个样本。

| 元素数 | group | 原生 Code256 + Torch 动量 | 只融合 Q/DQ + Torch 动量 | 完整 Code256 融合，含 pow | 历史 cube_lut 完整融合 | FP32 完整动量融合 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 65,536 | 128 | 0.1093 | 0.1187 | **0.0345** | 0.0284 | 0.0170 |
| 1,048,576 | 128 | 0.0976 | 0.1252 | **0.0414** | 0.0727 | 0.0354 |
| 62,914,560 | 128 | 3.945 | 2.610 | **0.442** | 0.464 | 0.658 |
| 125,829,120 | 128 | 7.969 | 5.332 | **0.884** | 0.906 | 1.298 |
| 125,829,120 | 512 | 7.893 | 4.816 | **0.803** | 0.879 | 1.291 |

group128 的两个大 buffer，完整 Code256 分别是 FP32 动量融合的0.672倍、0.681倍，但只是本地动量阶段。65,536和1,048,576元素时，新完整融合仍比 FP32 分别多约17.5和6.0微秒；很多小张量累加后不能忽略。小 shape 抖动较大，这里的完整调用事件范围也可能包含主机下发间隙；原始样本与同步 host wall 全部保留，例如1,048,576元素的历史版中位数为0.0366 ms、均值为0.0727 ms。不要只按均值排序推断稳定的 kernel 优劣。

历史 cube_lut 列使用不同解码数值，单独与自己的原生参考检查，不当作 Code256 的数值基线。两个 Code256 对照都缓存 codec 和码表，不在这张表里故意重复路径解析。原生 / split 的新 q/scale 复制回状态也计时；完整 producer 原地写回。FP32 和两个完整压缩 producer 复用预分配的 BF16 输出。

所有参考计算、位型检查和测时均在238的NPU上执行：

| 精度检查 | 结果 |
| --- | --- |
| group128，表中4种元素数与257行尾块 | split / 完整 Code256 与原生 Code256 的 q、FP32 scale、BF16 NS 输入逐位相同 |
| group512，125,829,120元素与257行尾块 | 同上 |
| group128/512，全零、1e-7、1、32倍幅值 | 完整 Code256 三项逐位相同、NS 输入有限 |
| group128/512，各连续500步，前3步、每50步及最后一步 | 共26个检查点三项逐位相同、NS 输入有限，无 NaN |
| 历史 cube_lut 融合 | 对应 shape 的单步与自己的原生 cube_lut 参考逐位相同 |
| 目标 A5 整网 loss、完整 iteration 和多卡最慢 rank | 未在本轮验收 |

这里的“相同”是融合与对应原生算法一致，不是说 HiF8 等于 FP32，也不是训练 loss 结果。连续检查使用同一组随步数变化的合成 FP32 梯度；没有使用不可访问的真实训练数据。

历史 helper 在 CPU 构建的固定逆变换表按原实现作为输入资产加载到 NPU，待测动量和参考输出都在 NPU 上计算；没有用 CPU 重算一套动量参考。Code256 则使用 NPU FP32 pow 构建的256项表，两种表不混用。

原始记录：[group128 大 buffer](validation_data/code256_20261119/full_m224_g128_n125829120_card6_a1/result.json)、[group128 其他 shape](validation_data/code256_20261119/full_m224_g128_timing_card6_a1/result.json)、[group128 连续500步](validation_data/code256_20261119/full_m224_g128_precision500_card6_a1/result.json)、[group512 大 buffer / 连续500步](validation_data/code256_20261119/full_m224_g512_n125829120_card6_a1/result.json)、[构建与源文件哈希](validation_data/code256_20261119/build_v1/code256_momentum_build.json)。这些有效轮没有监测到其他同卡进程，flush / call 计数一一对应。`full_m224_g128_more_card6_a1` 至 `a4` 受干扰作废，保留原始记录但不纳入表格。小张量不自动继承大张量收益；每个张量仍需下发 grouped pow 和主 kernel，后续可研究按 bucket 合并。

按理想主要读写字节估算，FP32 producer 为14B/元素；完整 Code256 为 `8 + 16/group_size` B/元素，包含独立 pow 对 scale/root 的读写，不包含码表重复加载、对齐及硬件额外流量。流量下降是分析，不是带宽计数器测量。

## 如何接入

这是显式实验接口，生产 `MuonRuntime` 的默认 JSON 后端没有自动切换。必须替换调用方的**整个动量更新区段**，不能在新 producer 前后再执行旧的量化、反量化或动量更新。

先在训练机激活训练 Python、source 对应 CANN，安装这次仓库源码后再编译；A5 使用 `a5`，238 的 950PR 使用 `a5pr`，不要复制其他机器的 `.so`：

```bash
python -m pip install . --no-deps --force-reinstall
python -m hif8_muon_dropin.experimental.code256_momentum \
  --target a5 --output /path/to/new_code256_momentum_build
```

同一份源码的 `a5` 目标在238的CANN9.2编译器上已通过构建；这是编译检查，没有在A5执行 kernel，不替代目标训练 Python / TorchNPU2.12 下的重新编译与实机验收。[A5构建记录](validation_data/code256_20261119/build_a5_compile_only_v1/code256_momentum_build.json)。

初始化一次；这里的 `momentum_adapter` 指训练侧当前提供 `_code256_table` 的模块：

```python
from hif8_muon_dropin.experimental.code256_momentum import Code256Momentum

table = momentum_adapter._code256_table(gradient.device)
producer = Code256Momentum(build_dir, table, device=gradient.device,
                           group_size=128, dst_type_max=224.0)

# 新训练：零动量初始化一次。已有 Code256 q/scale 则继续使用，不能重置。
q, scale = producer.encode(torch.zeros_like(gradient, dtype=torch.float32))

# 每步：gradient 已完成原有 unscale、梯度归约和全局 clip=1。
ns_input = producer.update_(q, scale, gradient, beta=beta)
# 接原 AllToAll、原 CANN NS、原 FP32 master 更新。
```

[带状态元数据检查的调用示例](../examples/code256_momentum_full_fusion.py) 同时展示初始化和稳态调用。接口支持连续、32 字节对齐的 FP32 梯度、Nesterov、group128/512、完整分组；q 是二维 uint8，scale 每组一个 FP32，返回值是梯度原形状的 BF16 NS 输入。两个真实大 buffer 都满足完整分组。尾组补零由调用方显式处理，不能默默截断。

已有的 gamma2.5 或 `cube_lut` checkpoint 必须用对应原 decoder 显式迁移。Code256 checkpoint 必须核对 gamma、group、m、原形状和码表生成约定；本示例不接管原训练框架的 checkpoint 生命周期。

当前 `origin_code/muon.py` 的 `_update_muon_momentum()` 在所有参数准备完成后，才进入 AllToAll / NS 流水。可在这个准备阶段把每个参数的旧 DQ/update/Q 整段替换成 producer；不修改通信顺序。仅仅把 kernel 提交到另一个 stream，不能证明耗时已被通信掩盖。

## 训练侧现有 getter 的低成本修正

用户贴出的 `_get_fused_codec` 缓存了实例，但在每次命中实例缓存之前仍调用 `os.path.realpath(build_dir)`。编码和解码各调用一次；这会在每个张量、每个 step 重复做主机文件路径检查。

在函数定义上增加整段缓存，不需要重编译原 QDQ kernel：

```python
@lru_cache(maxsize=16)
def _get_fused_codec(device):
    # 保留现有函数体。
    ...
```

也可在初始化阶段调用 [cache_codec_getter](../hif8_muon_dropin/experimental/code256_integration.py)。build 目录在进程生命周期内保持固定；重新配置时显式清除缓存或重启训练进程。构造器、码表和路径检查均放在稳态计时之前。

[拆分路径诊断脚本](../hif8_muon_dropin/experimental/code256_triage.py) 复现 getter 与缓存后的路径，并分别计时量化、反量化和 Q→DQ。后一个边界没有动量更新，不能代替上面的完整动量对照。[独立原始记录](validation_data/code256_20261119/getter_triage/m224_g128_n65536_card1_a1/result.json) 使用物理卡1，不能与物理卡6的绝对耗时横向计算加速比。

这能删除已确认的热路径主机开销，但没有目标 A5 trace，不能据此把整网每步增加的 100 ms 全部归因于它。

## 与通信、NS 重叠的后续位置

完整融合先减少本身的工作量。进一步重叠需要按 bucket 准备动量，在一个 bucket 的 NS 输入就绪后提交该 bucket 的 AllToAll，同时准备后续 bucket；这要求核对原有 bucket 顺序、依赖事件和双缓冲区生命周期。全局 clip 仍先完成，不能为提前执行动量而绕过 clip。

本版 Code256 的分组 scale 根也是后续可调度的工作：它只依赖上一轮的新 scale，有机会在状态写回后与后续 NS / 通信并行，供下一次动量更新使用。但需要根缓存、完成事件、checkpoint 恢复和跨 stream 生命周期管理；本版仍把 pow 放在完整调用里计时，不声称这部分已经隐藏。

Vector / Cube 有不同执行资源，但 NS epilogue 和通信也会使用其他共享资源。是否真正重叠及 iteration 是否不增时，必须用目标 A5 的整步 trace 和吞吐验证，不能把孤立算子的耗时相减当作整网收益。

## 复现入口

[完整动量对照脚本](../hif8_muon_dropin/experimental/code256_momentum_check.py) 比较原生 Code256、分拆融合 Code256、完整融合 Code256、历史 `cube_lut` 完整融合和 FP32 完整动量融合。Code256 的两种融合均与原生 Code256 对齐；历史版单独与自己的原生 `cube_lut` 参考对齐。

需要重建三个目标本地实验库；仅调用新 producer 时，只需前面的 `code256_momentum` 构建。完整对照从仓库根目录执行，下面卡号需选择目标机器实际空闲且允许使用的物理卡：

```bash
python -m hif8_muon_dropin.experimental.gamma3_code256 \
  --target a5 --output build_code256_split
python -m hif8_muon_dropin.experimental.gamma3_build \
  --target a5 --output build_gamma3_legacy

python -m hif8_muon_dropin.experimental.code256_momentum_check \
  --physical-card 6 --build /path/to/new_code256_momentum_build \
  --split-build build_code256_split \
  --split-source hif8_muon_dropin/experimental/gamma3_code256.py \
  --legacy-build build_gamma3_legacy \
  --legacy-source hif8_muon_dropin/experimental/gamma3_runtime.py \
  --legacy-helper origin_code/companding_accel.py \
  --groups 128 --target 224 --steps 500 \
  --numels 65536 1048576 62914560 125829120 \
  --output /path/to/new_evidence_directory
```

每次完整调用前同 stream 读写 256 MiB，恢复状态在驱逐前完成；驱逐和恢复不计时，编码与状态写回全部计时。脚本记录物理卡映射、规格、源码 / 库哈希、原始 NPU event 与同步 host wall 样本及其他进程监控。
