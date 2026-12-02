# NS 与你提供的 PanGu 乘加实现对齐

2026-11-04，v0.2.2 实验候选。新增 `ns.backend="cann_scaled"`；原始默认值和旧 `native_fused` 保留。新路径使用你提供的 `cann_ops_nn.fused_matmul` 接口及完整 NS 循环。

## 先说差异

前一版没有采用你提供的这个乘加接口。旧 `native_fused` 会先生成 BF16 的 `c*A`、`b*A`、`a*X`，再交给原生乘加；你提供的版本把系数留到乘加算子的 `alpha/beta` 中。**数学公式相同，浮点舍入位置不同，所以输出可能不同。** NS 连续迭代会传播这些差异；目前没有证据把 A5 第 3 步 NaN 的根因归到这里。

`cann_ops_nn` 的内部累加精度、系数运算精度和最终转换顺序，不能仅凭这段 Python 适配层确定。两个全 1 探针验证的是接口基本语义，也不能替代完整 NS 或真实训练 loss。

| 项目 | 原始 `original` | 旧 `native_fused` | 新 `cann_scaled` |
| --- | --- | --- | --- |
| 归一化 | `X/(norm(X)+1e-7)` | 相同 | 相同 |
| 每轮 Gram | `A=X@X.mT` | 相同 | 相同 |
| B | `b*A+(c*A)@A` | 先算 `b*A`、`c*A`，再乘加 | `fused(A,A,x3=A,alpha=c,beta=b)` |
| X | `a*X+B@X` | 先算 `a*X`，再乘加 | `fused(B,X,x3=X,alpha=1,beta=a)` |
| 输入布局 | 原张量布局 | 2D/3D，按旧分支处理 | 归一化后拉平成连续 3D，结束后恢复 |
| 乘加接口 | PyTorch 表达式 | 2D/单 batch 用 `torch_npu.npu_fused_matmul`，多 batch 用 `torch.baddbmm` | `cann_ops_nn.fused_matmul` |

这里没有给 NS 做 HiF8 量化。动量生产阶段输出 BF16，FP32 动量和 HiF8 动量两组都由相同的 BF16 NS 处理。高精度动量基线不等于 FP32 NS。

你提供的函数本身没有转换 G 的 dtype，也没有把归一化显式升为 FP32；新路径保留这个约定。验证工具另外覆盖 FP16，训练里的动量 producer 仍输出 BF16。

## 新路径的实际流程

```text
BF16/FP16 输入 G
  → 如果行数多于列数，转置最后两轴
  → X = X / (torch.norm(X, dim=[-2,-1], keepdim=True) + 1e-7)
  → 保存原 shape，reshape(-1, rows, cols).contiguous()
  → 每轮：A = X @ X.mT
           B = scaled_add_matmul(A, A, A, alpha=c, beta=b)
           X = scaled_add_matmul(B, X, X, alpha=1.0, beta=a)
  → 恢复原 shape，必要时转置回来
```

五组系数保持 `(4.0848,-6.8946,2.9270)`、`(3.9505,-6.3029,2.6377)`、`(3.7418,-5.5913,2.3037)`、`(2.8769,-3.1427,1.2046)`、`(2.8366,-3.0525,1.2012)`。仍按 `coeffs[:steps]` 执行。

融合发生在每轮后两次矩阵乘加；五轮仍有 15 次矩阵乘法及 Python 循环。

代码入口：

- [pangu_ns.py](../hif8_muon_dropin/pangu_ns.py)：对应你提供的循环，仅增加可关闭的逐阶段检查回调。
- [scaled_matmul.py](../hif8_muon_dropin/scaled_matmul.py)：请求时才导入厂商包并实际探测接口；成功结果按设备、型号、dtype 缓存。
- [runtime.py](../hif8_muon_dropin/runtime.py)：按 config 调度，FP32/HiF8 动量共用此 NS。
- [upstream/pangu_scaled_ns.py](../upstream/pangu_scaled_ns.py)：独立保留你提供的完整循环，供逐项核对。

替换文件的公开函数也兼容 `zeropower_via_newtonschulz5(G, steps, scaled_add_matmul=None)`。只传前两个参数仍走原始表达式；优化器内部由 runtime 读取 config。直接调用第三个参数时，调用方应提供已验证的接口。

## 怎样切换和公平比较

训练环境需要与当前 CANN/ops-nn 配套的 `cann_ops_nn`。可运行 `bash install.sh --with-cann-ops-nn`，从当前 CANN 自带的 wheel 安装 Python 包，同时核对本地 V2 入口符号；这不会升级 torch/CANN，也不会下载未知版本。若当前 CANN 没有该 wheel 或底层 V2 算子，安装会报错。首次请求新后端时检查 FP16/BF16、型号、连续 3D 输入及非单位系数是否生效。缺少包或探针失败会明确报错；即使 `runtime.fallback="native"`，也不会悄悄改回另一个 NS。

| config | 动量 | NS | 比较用途 |
| --- | --- | --- | --- |
| `baseline.json` | 原始高精度 | 原始 | 原始对照 |
| `ns_cann_scaled_only.json` | 原始高精度 | 你提供的乘加 | 与 baseline 对比，隔离 NS 改动 |
| `fp32_cann_scaled.json` | 融合 FP32 | 你提供的乘加 | 融合高精度基线 |
| `hif8_native_cann_scaled.json` | 原生 HiF8 | 你提供的乘加 | 分离动量量化本身与融合实现 |
| `hif8_cann_scaled.json` | 融合 HiF8，gamma=2.5/group=128/m=15 | 你提供的乘加 | 与融合 FP32 比动量压缩净影响 |

新增配置全部关闭通信重叠、master 保持 FP32，`runtime.fallback="error"`，防止测速时混入其他动量后端。比较训练 loss 时，各组从同一初始 checkpoint、同一数据顺序起跑；不把不同动量历史的 checkpoint 混在一起比较。可先把配置中的 `diagnostics.enabled` 设为 true，沿用默认前 10 步检查；正式测速前关闭。

```bash
export HIF8_MUON_CONFIG="$(pwd)/configs/fp32_cann_scaled.json"
python -m hif8_muon_dropin doctor
# 再执行原来的训练命令；HiF8 对照改为 hif8_cann_scaled.json。
```

doctor 不创建 NPU 张量。它显示包可导入，并不代表已经通过乘加探针。

## 目标机逐轮精度检查

先 source 训练机自己的 CANN 环境。下面卡号只是例子，先确认空闲；238 禁止物理卡 0。

```bash
python -m hif8_muon_dropin ns-check \
  --physical-card 2 --output runs/ns_cann_01

# 检查实际 NS 输入 shape；大的矩阵会明显增加运行时间和临时显存。
python -m hif8_muon_dropin ns-check \
  --physical-card 2 --output runs/ns_cann_large_01 \
  --shapes 61440,2048 --dtypes bfloat16 --magnitudes 0.01

# 实际厂商包可用后，才计时；额外带上 --include-legacy 可对照旧后端（2D/3D BF16）。
python -m hif8_muon_dropin ns-check \
  --physical-card 2 --output runs/ns_cann_timing_01 \
  --shapes 128,512 --dtypes bfloat16 --magnitudes 0.01 --benchmark
```

结果 `result.json` 保存：与独立的你提供的循环是否逐值相同、未融合版本与旧原始版本是否相同、与 FP32 NS 的最终/逐轮相对 L2 和最大绝对差、版本/源码哈希、设备映射、完整 256 MiB flush 计数及干扰记录。FP32 参考从同一份 BF16/FP16 输入转 FP32，隔离 NS 运算精度差别；不包含输入转换前的信息损失。

没有擅自把某个 FP32 偏差阈值当作训练通过标准。可用 `--reference-limit 0.05` 显式设置诊断门槛；这仍不能代替训练 loss。计时为同卡、每次调用前完整 flush，探针在计时前完成；保存三轮各 101 个有效样本，预热每组 10 次。调用次数/干扰不合格的结果作废。

开发用 `--contract-shim` 明确替换成 `torch.baddbmm` 测试替身，用于验证系数、三维布局及拒绝不支持接口的行为。该模式禁止计时，不是厂商精度、性能或 A5 验收。

## 目前的精度证据

| 对照 | 状态 | 能说明什么 |
| --- | --- | --- |
| 新循环与提供代码的算术 AST | 已通过本地静态检查，忽略的只有诊断回调 | 系数、归一化、转置、循环和 alpha/beta 位置一致 |
| 独立参考 / runtime / 测试替身的 NPU 对照 | 24 组逐值相同；BF16/FP16、2D/3D/4D、三档幅度 | 仅调用方映射与布局；不代表实际厂商算子 |
| 旧 `native_fused` vs 原始 BF16 NS | 本次 9 组逐值相同，relative L2=0 | 在这些输入下，旧后端保持原始表达式结果；不能说它必然有精度错误 |
| 原始 BF16 NS vs FP32 NS | 12 组相对 L2 约 1.998%–2.412% | 随机小矩阵的 NS 输出误差，不是训练 loss |
| 原始 FP16 NS vs FP32 NS | 12 组相对 L2 约 0.260%–0.331% | 验证工具另测的精度，不代表已改变训练 NS dtype |
| 实际 `cann_ops_nn` NS vs FP32 | 238 隔离 CANN 9.2，BF16 128×512：L2 0.55535%；与独立提供代码逐值相同 | 矩阵输出差异，不是训练 loss；更多记录见[新实测](MOMENTUM_OVERLAP.md) |
| A5 CANN 9.2 / torch 2.12 的训练 loss 与 NaN | 待实际训练环境验证 | 不能据此宣称已修复第 3 步 NaN |
| 先前 fused/native HiF8 动量同 NS 对照 | 第 5 步参数 L2 约 0.618%，超过 0.5% 门槛 | 历史失败继续保留，不因新增 NS 后端改成通过 |

当前没有新版整网加速结论。先通过目标机 NS 和真实训练 loss，再用相同 NS 的 FP32/HiF8 两组评估动量省显存是否增加整步耗时。

本次有效 NPU 轮次固定物理卡 2、Ascend950PR_957b，npu-smi 总 HBM 112 GiB，CANN 9.1 / torch 与 torch_npu 2.10；733 次调用对应 733 次同 stream 完整 256 MiB flush，未观察到同卡干扰。[验证数据](validation_data/ns_contract_20261104.json) 留存版本、源码哈希和逐用例记录。测试替身错误忽略 alpha/beta 时的两次探针均被拒绝；真实缺包路径也明确报错，没有自动换 NS。首次统计脚本在 4D 逐轮对照时失败，修正统计维度后重新完整执行，首轮未用于验收。

## 0.2.2 后续实测

238 上已安装并执行官方 CANN 9.2 自带的 `cann_ops_nn`，此前缺包描述仅对应 0.2.1 那轮环境。物理卡 4、112 GiB，BF16 128×512：原始 NS 平均 86.50 μs，实际 CANN NS 62.99 μs，三轮未观察到同卡干扰。用户训练的两组已经都使用 CANN NS，因此不能拿这项收益抵扣 HiF8 动量的新增耗时。当前完整 Muon 同 NS 对照、队列入口及按 bucket 重叠记录见 [MOMENTUM_OVERLAP.md](MOMENTUM_OVERLAP.md)。
