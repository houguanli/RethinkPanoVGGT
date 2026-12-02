# HiF8 Code256 动量完整融合与 1118 复测

> **历史记录（11 月 19 日）。** 旧版 producer 的自定义 HiF8 编码在极小 scale 下写出了非有限码。当前部署使用 [官方量化接入补丁和构建说明](CODE256_NATIVE_QUANT_CN.md)。

原生和完整融合共用 `companding_accel_1118.py` 的 Code256 原码表，固定 **γ=3、group128、动量量化上限 224**。

分段融合分开提交反量化、FP32 动量/Nesterov、量化和两次状态写回。旧实现每个已初始化参数每步还会两次解析 codec 构建路径。完整融合保留每组 scale 的 Torch FP32 立方根，随后在一个主 kernel 内查表、更新动量、输出 BF16 NS 输入和重新编码，原地写回 `q/scale`。[此前分段融合与回退分析](CODE256_FULL_MOMENTUM_CN.md)

## 完整动量更新同卡结果

2026-11-19 在 950-238 物理卡 5、Ascend950PR、CANN 9.2 复测。两组每次从相同的 q、scale 和 FP32 梯度开始。原生用 1118 的 `inverse_codes()`、Torch 动量更新和 `npu_dynamic_quant`，完整融合用同一张表。NPU event 计时包含分组 `pow`、BF16 NS 输入生成和动量状态写回。状态恢复和每次调用前同 stream 的 256 MiB 缓存驱逐在计时外。每个尺寸、每条路径 48 个有效样本。[逐次计时样本](validation_data/code256_reference_1118_20261119/timing_result.json)

| 元素数 | 原生 P50 | 完整融合 P50 | 加速比 |
| ---: | ---: | ---: | ---: |
| 65,536 | 33.0 µs | 6.7 µs | 4.92× |
| 1,048,576 | 65.2 µs | 17.0 µs | 3.83× |
| 62,914,560 | 4.659 ms | 0.488 ms | 9.54× |
| 125,829,120 | 9.342 ms | 0.906 ms | 10.32× |

四个尺寸的首步 q、FP32 scale 和 BF16 NS 输入均逐位一致。计时覆盖单个动量张量的本地更新。此前训练侧每步约 100 ms 的回退和整网 loss 仍需目标训练跑数确认。

## 用最新版 Muon 接入

在训练工程中，把补丁应用到新版 PanGu `muon.py`。验证用底稿的 SHA256 为 `5b817e1617f96867ac54dd5625ea68cee56061a79470d6df0c357636494322c6`。producer 接管符合 γ=3、group128、m=224 的已编码 Nesterov 动量状态。[Muon 接入补丁](../examples/pangu_muon_code256_1118.patch)

进入本仓库根目录，在目标训练 Python 与 CANN 环境中构建。950PR 使用 `a5pr`，A5 使用 `a5` 并在目标机复测。[运行时与构建](../hif8_muon_dropin/experimental/code256_producer.py) · [内核](../hif8_muon_dropin/experimental/code256_producer_kernels.py)

```bash
patch -p1 --dry-run -d "$PANGU_ROOT" < examples/pangu_muon_code256_1118.patch
patch -p1 -d "$PANGU_ROOT" < examples/pangu_muon_code256_1118.patch

python -m hif8_muon_dropin.experimental.code256_producer --target a5pr \
  --output "$PWD/build_code256_producer"

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HIF8_MUON_STATE=1
export HIF8_MUON_GROUP_SIZE=128
export HIF8_MUON_COMPANDING=1
export HIF8_MUON_COMPANDING_GAMMA=3
export MUON_COMPANDING_IMPL=code256_int32
export HIF8_MUON_FUSED_CODE256=0
export HIF8_MUON_CODE256_REFERENCE_MODULE=origin_code.companding_accel_1118
```

两组使用上面的公共配置。不融合组清空 `HIF8_MUON_CODE256_PRODUCER_DIR`，融合组将它指向 `$PWD/build_code256_producer`。训练侧 `hif8_optimizer_state.py` 提供 group128、m=224 的原生编码，首次编码与 warmup 转换都调用它。显式参考模块让 producer 和尾组等回退调用共用 1118 原表。未指定参考模块时，Muon 使用训练侧的 PanGu 表。

## 对齐 1118 的原始 Code256

原文件用 FP64 求码值的根，再存成 FP32。PanGu 直接在 NPU 上用 FP32 求根。两张表有 126 项有限值的位型不同，最多相差 2 ULP。在 950PR 物理卡 6、group128、m=224 上，完整 producer 使用 1118 原表时，65,536 个元素连续 100 步的 `q`、FP32 scale 和 BF16 NS 输入全部逐位一致。使用 PanGu 表对照同一个 1118 参考，首步 NS 有 1 个元素的位型不同，第 100 步分别有 15 个 q 字节、1 个 scale 和 57 个 NS 元素不同。[精度记录](validation_data/code256_reference_1118_20261119/result.json)

用 Muon 动量入口和合成梯度验证了 1118 配置下的普通首次编码、FP32 warmup 转换、尾组和非 Nesterov 回退。四组各跑 12 步，持久状态和 BF16 NS 输入均逐位一致。PanGu 配置的两个回归用例也逐位一致。[入口精度记录](validation_data/code256_reference_1118_20261119/entry_result.json)

## 复测文件

基准脚本接受参考文件、producer 构建目录和空闲的非零物理卡号。输出保留每次 NPU event 时间、物理设备信息、精度和驱逐计数。[计时脚本](validation_data/code256_reference_1118_20261119/bench_1118.py) · [精度脚本](validation_data/code256_reference_1118_20261119/check_1118.py)
