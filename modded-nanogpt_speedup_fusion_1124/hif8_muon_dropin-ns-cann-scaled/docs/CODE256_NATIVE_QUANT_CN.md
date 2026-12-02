# 1118 Code256 动量接入官方 HiF8 量化

Muon 动量使用 1118 原始 Code256 根码表、γ=3、group size=128、m=224。自定义算子融合查表反量化、FP32 动量和 Nesterov 更新，并写出 BF16 NS 输入和 BF16 立方结果。官方算子负责分组定标并生成 HiF8 q 和 FP32 scale。

```python
q, scale = torch_npu.npu_dynamic_quant(
    cubed_bf16,
    dst_type=torch_npu.hifloat8,
    quant_mode="pertoken",
    dst_type_max=224.0,
)
```

每行对应一组 128 个元素。首次编码、warmup 转换、尾组和其他动量回退也使用同一官方接口。分段入口见 [Code256QDQ](GAMMA3_CODE256_FUSION_CN.md)。批量入口可以把独立张量的组拼到一个 BF16 缓冲区，用一次官方调用定标，再写回各张量原有的 q 和 scale。新实现增加临时 BF16 立方缓冲区，持久动量仍是每元素 1 字节的 HiF8 q 加每 128 元素一个 FP32 scale。

## 小值复现与验证

950-238 的 Ascend950PR 物理卡 1 上，原始动量峰值为 `1e-12` 的一组数据，立方后 BF16 峰值约为 `9.99e-37`。两条路径的 scale 位型一致，值约为 `4.46e-39`，落在 FP32 次正规数范围内。旧自定义量化写出 115 个非有限 q 码，下一步反量化后 BF16 NS 输入出现 115 个非有限值，其中 NaN 为 18 个。新版与 1118 原生对照的 q、scale 以及两步的 BF16 NS 输入均逐位一致。这里的 `1e-36` 量级指传给量化算子的 BF16 立方结果。

同一设备上，16 组小值和对照值、129 元素尾组、64 步批量动量轨迹均逐位对齐。分段接口对 group128 与 group512 的三个小值尾组用例也逐位对齐。[小值复测和分段结果](validation_data/code256_native_quant_20261120/split_result.json)

Muon 入口的首次编码、FP32 warmup 转换、尾组和非 Nesterov 回退各跑 12 步，q、FP32 scale 和 BF16 NS 输入逐位一致。[Muon 入口记录](validation_data/code256_native_quant_20261120/entry_result.json)

上一轮单张量 NPU event P50 包含 scale 求根、动量更新、NS 输入生成和状态写回。每次调用前在同一 stream 驱逐 256 MiB，在计时外恢复状态。每条路径各 11 个有效样本。[实机结果](validation_data/code256_native_quant_20261120/result.json)

| 元素数 | 1118 原生未融合 | 融合前半段 + 官方量化 |
| ---: | ---: | ---: |
| 65,536 | 33.39 µs | 10.94 µs |
| 1,048,576 | 62.56 µs | 23.37 µs |

A5 和 A5PR 均编译通过。PanGu 在 A5 真机上的训练 loss、每步耗时和此前约第 50 步的 NaN 仍待现场回归。[A5 producer 编译清单](validation_data/code256_native_quant_20261120/a5_layout_build.json)

## 边界与 checkpoint 恢复

950PR 物理卡 5 对照覆盖了正负零、最小 FP32 次正规 scale、动量及 Nesterov 抵消，以及 1 到 1,793 组内的 13 个分块尺寸。q、scale、BF16 NS 输入逐位一致。空张量走完两步动量更新。分组数未对齐的批次和共享状态批次按单张量顺序处理，结果也逐位一致。[实机边界与恢复结果](validation_data/code256_native_quant_20261120/edge_cases_result.json)

PyTorch 的 `is_contiguous()` 只反映逻辑连续性。测试中构造的 FRACTAL_NZ 梯度也返回 True。producer 和分段反量化会检查 NPU 的物理格式。构造的 FRACTAL_NZ 在 producer 入口回退，q 和 scale 均没有写入。普通布局的正负零、次正规数、相消、分块及溢出样本共 26 组用例逐位对齐。分段的 group128 和 group512 尾组也复测通过。

旧的标准优化器恢复会把 q 强转成参数类型。BF16 参数还会把 FP32 scale 或 warmup 动量降成 BF16。补丁恢复原始 uint8 q 和 FP32 scale，warmup 动量按 FP32 恢复。FP32/BF16 参数各覆盖压缩与 warmup 状态，恢复后连续三步与不中断运行逐位一致。这个验证覆盖标准 `Muon.load_state_dict`，分布式 DCP 的保存与恢复需在目标训练工程验收。

刻意提供立方溢出的输入或上游 Inf/NaN 时，官方对照也会产生非有限 scale 或 NS 输入。检查旧 checkpoint 时以 q 和 scale 均有限为准，首步 loss 正常时动量仍可能已被旧编码污染。

## A5 接入

在目标机激活实际的训练 Python 与 CANN 环境，用本轮源码从本仓库根目录重新构建。未接入过 1118 的训练工程应用 [完整补丁](../examples/pangu_muon_code256_1118.patch)。已经使用 11 月 19 日版 1118 接入的工程应用 [升级补丁](../examples/pangu_muon_code256_native_quant.patch)。已经接入 11 月 20 日官方量化版的工程应用 [checkpoint 修补](../examples/pangu_muon_code256_checkpoint.patch)。这些补丁都针对从 `$PANGU_ROOT` 可见的 `PanGu/optimizer/muon.py`，先用 `patch -p1 --dry-run -d "$PANGU_ROOT"` 核对匹配。

```bash
python -m hif8_muon_dropin.experimental.code256_native_quant \
  --target a5 --output "$PWD/build_code256_native_quant_a5"

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HIF8_MUON_STATE=1
export HIF8_MUON_GROUP_SIZE=128
export HIF8_MUON_COMPANDING=1
export HIF8_MUON_COMPANDING_GAMMA=3
export MUON_COMPANDING_IMPL=code256_int32
export HIF8_MUON_CODE256_REFERENCE_MODULE=origin_code.companding_accel_1118
export HIF8_MUON_FUSED_CODE256=0
export HIF8_MUON_CODE256_PRODUCER_DIR="$PWD/build_code256_native_quant_a5"
```

所有训练 rank 使用同一份设置。构建目录应包含 `code256_native_quant_build.json`，其中 `encode` 为 `torch_npu.npu_dynamic_quant`。从最近验证有限的 checkpoint 复跑曾出现 NaN 的区间。做同一 1118 码表的未融合对照时，仅清空 `HIF8_MUON_CODE256_PRODUCER_DIR`，双方继续使用官方量化。显式组批的调用方直接用 `Code256NativeQuantProducer.update_many_`。[构建与运行时](../hif8_muon_dropin/experimental/code256_native_quant.py) · [融合内核](../hif8_muon_dropin/experimental/code256_native_quant_kernels.py)
