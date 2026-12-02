# HiF8 Gamma3 Code256 分段接口

`quant_dequant(..., codec=codec)` 在 `MUON_COMPANDING_IMPL=code256_int32` 时，使用官方 HiF8 量化和融合查表反量化。把动量更新和 Nesterov 也融合的接入见 [官方量化 producer](CODE256_NATIVE_QUANT_CN.md)。

| 路径 | 执行内容 |
| --- | --- |
| 量化 | Torch 执行 FP32 立方并转 BF16，再调用官方 `torch_npu.npu_dynamic_quant` 生成 HiF8 q 和 FP32 scale。 |
| 组级 `pow` | Torch 对每组 scale 求 FP32 立方根。 |
| 反量化算子 `gamma3_code256_decode` | 用 q 原始字节查 256 项 FP32 根码表，再乘本组 scale 的立方根。 |

`companding_accel_1118.py` 的 `code_table_for(device)` 用官方 HiF8 单位 scale 解码，对码值用 FP64 求立方根再转 FP32，每个设备缓存一份。原文件默认使用 `cube_lut`。该模式先反量化到 BF16，再按 BF16 位型查根表。使用 Code256 时应显式设置下列环境变量，以便沿用 1118 的 Code256 数值路径。兼容参数 `reconstruct_in_kernel=True` 会同时返回用同一 FP32 `pow` 和查表算子重建的结果。

## 编译和调用

在项目根目录激活目标机的训练 Python 和 CANN 环境。950PR 用 `a5pr`，A5 用 `a5`。构建输出指向新目录。

```bash
python -m hif8_muon_dropin.experimental.gamma3_code256 \
  --target a5 --output "$PWD/build_gamma3_code256_native_a5"
export MUON_COMPANDING_IMPL=code256_int32
```

```python
from origin_code.companding_accel_1118 import code_table_for, quant_dequant
from hif8_muon_dropin.experimental.gamma3_code256 import Code256QDQ

# x 是目标 NPU 上非空的 FP32 或 BF16 动量张量。
codec = Code256QDQ("build_gamma3_code256_native_a5", device=x.device)
code_table_for(x.device)

options = dict(gamma=3.0, group_size=128, dst_type_max=224.0, return_encoded=True)
restored, q, scale = quant_dequant(x, codec=codec, **options)
```

分段入口支持 group128 或 group512。原函数缺省 m=15，当前 Muon 动量显式传 m=224。入口把输入拉平并补齐尾组，返回原形状的 FP32 `restored`、二维 `uint8` HiF8 载体和每组一个 FP32 scale。连续 NPU 缓冲区需满足 32 字节对齐。查表反量化检查 q、scale 和码表的物理格式，要求线性存储。省略 `codec` 可用原生对照，双方共用官方量化和 1118 码表。

## 验证

950PR 真机复测覆盖 group128 的 129 元素（m=224）、257 元素（m=15）和 group512 的 513 元素（m=224）。输入包含让 BF16 立方结果落在约 `1e-36` 的值。三组的 q、FP32 scale、FP32 重建均与原生对照逐位一致。[实机记录](validation_data/code256_native_quant_20261120/split_result.json)

A5 与 A5PR 解码算子均编译通过。[A5 编译清单](validation_data/code256_native_quant_20261120/a5_qdq_layout_build.json)

## 源文件

- [1118 原始参考](../origin_code/companding_accel_1118.py) 提供 `quant_dequant`、`inverse_codes` 和码表。
- [Code256QDQ](../hif8_muon_dropin/experimental/gamma3_code256.py) 提供构建入口及官方量化调用。
- [反量化内核](../hif8_muon_dropin/experimental/gamma3_code256_kernels.py) 实现查表与缩放。
