# HiF8 Muon 单文件接入包

**nanoGPT Track 3 接入。** nanoGPT 的两次 `lerp` 有专用的 FP32 和 HiF8 融合后端，可用同一训练入口切换四组对照。编译、启动和 checkpoint 用法见 [nanoGPT 使用说明](nano_gpt/README.md)。

**11 月 20 日 Code256 修正版。** 1118 动量使用官方 `torch_npu.npu_dynamic_quant` 生成 q 和 scale。A5 构建、补丁及 950PR 小值复现见 [官方量化接入](docs/CODE256_NATIVE_QUANT_CN.md)。

**2026-11-19：Code256 完整动量融合实验接口。** 之前整段 producer 融合与“只融合量化 / 反量化”的范围不同；新接口将 Code256 的解码、动量更新、Nesterov、companding 和编码写回合进一个主 kernel，保留原 FP32 分组 pow。对照、数值约定和调用例子见 [完整动量融合说明](docs/CODE256_FULL_MOMENTUM_CN.md)。生产 JSON 默认后端不变，A5 整网耗时和 loss 仍待验收。

**2026-11-18 / v0.2.4：可安装的 HiF8＋INT16 master 融合 codec。** split 使用原生 `torch_npu.npu_quantize` 加融合 rho kernel，merge 为单融合 kernel；提供 current/delayed scaling、正向10步刷新、反向128样本FIFO平均及显式margin搜索接口。本版补充融合 FP32 更新＋原生量化与 BF16 dynamic quant 对照，修正尾部统计累积和标量统计写回；更新后需要重新编译 master 库。[安装、真实调用例子和公平对照说明](docs/MASTER_CODEC_FUSED_CN.md)。现有 momentum/NS JSON 仍保持 FP32 master；整网 owner、q 发布和前后向绑定需按交接文档接通。

**2026-11-04 / v0.2.2 实验候选：新增普通 Muon 的按 bucket 动量流水和原生队列入口；默认关闭。** 目标是把 HiF8 动量处理放进已有 AllToAll／NS 窗口。接入、完整耗时边界及实测结果见 [量化掩盖说明](docs/MOMENTUM_OVERLAP.md)。238 已在隔离的官方 CANN 9.2 栈装好并实际运行 `cann_ops_nn`。此前新增的 `cann_scaled` NS 后端 系数通过 `alpha/beta` 传入 `cann_ops_nn.fused_matmul`，不提前乘进 BF16 张量。差异、同 NS 对照配置与逐轮精度检查见 [NS 对齐说明](docs/NS_ALIGNMENT.md)。原有默认值和旧后端保留。A5 第 3 步 NaN 的根因及修复效果仍待现场验证，先前 [A5 NaN 定位说明](docs/A5_NAN_DIAGNOSIS.md) 和失败精度门槛继续保留。

本轮也完成了真实设备时间线、NS准备门控及两种数学候选的验证：**目前仍未达到加入HiF8后整步零增时。** 精确BF16逆幂查表保住了500步数值但没有提速；Cube旋转后线性HiF8的500步合成误差比原幂编码大，未替换生产路径。时间线图、精度表、失败结果和复现入口见 [流水与Cube方案研究](docs/CUBE_COMPANDING_OPTIONS.md)。

基于你提供的完整 `moun_companding_complete.py`，同时接入 `Muon` 和 `FsdpMuon`。安装依赖和编译算子后，训练工程只需替换原来的一个优化器文件，再用 JSON 配置切换实验组。构造参数、训练启动方式、LR、weight decay、AdamW 参数分支继续沿用原来的代码。

原有单文件替换流程交付 **动量压缩/融合 + BF16 NS 融合**。这条流程中的Master沿用训练框架原有FP32路径；新增压缩master需显式调用codec并完成框架绑定。实际参数dtype由训练框架管理，可以从运行报告核对。

准备接入 **HiF8＋INT16 master 整网实验**的同事，先看 [整网接入与验证交接](docs/MASTER_WEIGHT_FULL_NETWORK_HANDOFF_CN.md)：包含加载、训练与分桶流水、源码改动、Kernel B 对接和 B0/B1/B2 验收顺序。Master 整网适配尚待实现，现有安装脚本与 JSON 不会启用它。

验证范围和精度表见 [docs/VALIDATION.md](docs/VALIDATION.md)。**真实训练 loss 是核心验收项**，操作和日志对比工具见 [docs/LOSS_ACCEPTANCE.md](docs/LOSS_ACCEPTANCE.md)。实际 Pangu/FSDP/HSDP 多卡训练、loss、吞吐及“整步不增加耗时”需要在你的训练环境验收。

## 1. 安装并替换一个文件

在原来能训练的 **Linux Ascend 环境**中运行。使用训练原有的 Python、torch、torch_npu、CANN；本包不会替换它们。历史验证栈是 Ascend950PR + CANN 9.1.0 + torch/torch_npu 2.10 + Python 3.10。A5/9.2/2.12 是当前现场待验收目标。

```bash
git clone --branch ns-cann-scaled https://github.com/GuoHaoren/hif8_muon_dropin.git
cd hif8_muon_dropin

# 先激活你原来的训练 Python 环境，并 source 对应的 CANN set_env.sh。
# 将下面的路径改为训练工程里原有优化器文件的实际路径。
bash install.sh --python "$(command -v python)" \
  --target a5 --rebuild \
  --optimizer-file /path/to/training/optimizer/muon.py
```

这条命令会安装包、编译两套 EasyASC 动量 kernel、备份原文件、原子替换指定文件。PR 机器改成 `--target a5pr`；省略 target 则只读 npu-smi 自动选择。`--rebuild` 重建旧缓存。EasyASC 源码已附带，安装期只编译，不执行 NPU 计算。

原文件 SHA256 必须与 `upstream/moun_companding_complete.py` 一致。若你在训练环境改过文件，请先查看 [改动差异](docs/optimizer_changes.patch)，合并必要改动后再处理；`--allow-source-drift` 仅用于明确接受覆盖已修改文件的情况。重复安装相同版本不会重复覆盖。

可指定 CANN 和编译目录：

```bash
bash install.sh --python /path/to/train/env/bin/python \
  --cann-path /usr/local/Ascend/cann-9.1.0 \
  --build-dir /path/to/local/cache/hif8_muon_ops \
  --optimizer-file /path/to/training/optimizer/muon.py

# 使用自定义编译目录时，启动训练也需要设置它；所有 rank 都要继承。
export HIF8_MUON_BUILD_DIR=/path/to/local/cache/hif8_muon_ops
```

不指定目录时，自动用 `~/.cache/hif8_muon_dropin/<环境及源码哈希>/`。训练与编译必须使用同一个 Python 环境和 CANN。换机器、CANN、torch、Python 环境或 kernel 源码后重新编译；不搬运 `.so`。多节点训练应在每个节点提前完成安装/编译。

仅使用原始后端或原生量化时，可以加 `--skip-build`；之后切到 EasyASC 后端之前再运行安装脚本编译。运行时不会临时编译。

## 2. 通过 config 切换实验

```bash
export HIF8_MUON_CONFIG="$(pwd)/configs/baseline.json"
python -m hif8_muon_dropin show-config
python -m hif8_muon_dropin doctor

# 然后执行原来的训练启动命令，确保每个 rank 都继承 HIF8_MUON_CONFIG。
```

配置在优化器创建时读取一次。切换配置应重启训练进程。`doctor` 检查导入、接口和二进制哈希，不分配 NPU 张量，不代表已经通过 NPU 验证。

| 配置文件（均在 configs 下） | 动量状态及更新 | NS | 用途 |
| --- | --- | --- | --- |
| `baseline.json` | 原始高精度更新 | 原始 BF16 NS | 对照 |
| `ns_fused_only.json` | 原始高精度更新 | 原生融合 NS | 单独看 NS 效果 |
| `fp32_fused.json` | EasyASC 融合高精度更新 | 原生融合 NS | 公平的融合高精度基线 |
| `hif8_native.json` | 原生量化/反量化保存 HiF8 动量 | 原生融合 NS | 看未融合量化的成本 |
| `hif8_fused.json` | EasyASC 融合 HiF8 动量更新与编码 | 原生融合 NS | 主要候选 |
| `hif8_momentum_only.json` | EasyASC 融合 HiF8 动量 | 原始 BF16 NS | 单独看动量压缩 |
| `hif8_gamma1.json` | 原生 HiF8，gamma=1 | 原生融合 NS | 关闭 companding，保留量化 |
| `hif8_fused_overlap.json` | EasyASC 融合 HiF8 动量 | 原生融合 NS | 额外开启实验性 AllGather/NS 重叠 |
| `ns_cann_scaled_only.json` | 原始高精度更新 | 你提供的 PanGu 乘加 NS | 隔离 NS 改动 |
| `fp32_cann_scaled.json` | EasyASC 融合 FP32 动量 | 相同 PanGu NS | 新的高精度融合对照 |
| `hif8_cann_scaled.json` | EasyASC 融合 HiF8 动量 | 相同 PanGu NS | 对比动量压缩净影响 |
| `hif8_native_cann_scaled.json` | 原生 HiF8 动量 | 相同 PanGu NS | 分离量化与融合的影响 |

所有常规 preset 默认关闭新增通信重叠。未设置配置且未设置旧 HiF8 环境变量时使用 baseline。JSON 的优先级高于旧 `HIF8_MUON_STATE` 等变量，建议实验统一使用 JSON。

## 3. 参数怎么改

最小配置示例，其余键自动填默认值：

```json
{
  "momentum": {
    "backend": "fused_hif8",
    "gamma": 2.5,
    "quant_mode": "pertoken",
    "group_size": 128,
    "m": 15.0,
    "warmup_steps": 0
  },
  "ns": {"backend": "native_fused"},
  "runtime": {"fallback": "native"}
}
```

- `gamma`：companding 指数，编码前 `sign(x)*abs(x)^gamma`，反量化后取逆指数。`1` 关闭 companding；也允许 `1.25`、`1.5`、`2.5` 等大于等于 1 的值。
- `m`：传给原生量化接口的 `dst_type_max`，可用 `15`、`224`；`0` 选择原生 HiF8 最大值 32768。它是量化目标范围，不是张量的固定乘数；每组 scale 仍由数据决定。
- `quant_mode="pertoken"`：`group_size` 为整数时先拉平分组，尾部补零，反量化后裁掉补零；为 `null` 时沿用张量尾轴量化。
- `quant_mode="pertensor"`：整张张量一个 scale，忽略 `group_size`。
- `warmup_steps`：前多少步保持高精度动量，之后编码并切换到 HiF8。第一步切换保留真实已有动量，不重置状态。
- `runtime.fallback="native"`：未覆盖的规格回退到原生实现并记录原因。设成 `"error"` 可以在正式测速时阻止意外回退。
- `ns.backend`：`original` 为原始表达式，`native_fused` 为前一版提前乘系数的原生融合，`cann_scaled` 为你提供的连续三维 `cann_ops_nn` 乘加流程。新后端缺少厂商包或系数探针不通过时明确报错，不受 momentum fallback 设置影响。

当前 EasyASC HiF8 快路径覆盖 **FP32 gradient、Nesterov=true、gamma=2.5、pertoken/group=128、连续张量、元素数可被 128 整除**；`m` 是运行时输入。EasyASC 高精度快路径也要求 FP32、Nesterov 和相同对齐条件。BF16 输入、其他 gamma/group、pertensor、尾部不对齐等走原生路径。两种输入都支持，但不能把原生回退的结果标成 EasyASC 加速。

动量配置目前只支持HiF8，不启用MXFP8或HiF8 NS matmul。旧动量原生路径包含FP32→BF16转换，属于该路径被测成本；新增master codec的原生量化输入保持FP32。

运行后可在已有日志位置输出：

```python
print(optimizer.hif8_runtime_report())
```

报告含配置哈希、后端调用次数、回退原因和参数 dtype。这里的 `optimizer` 指底层 `Muon` 或 `FsdpMuon`，若框架有 wrapper，先取出它包装的优化器。

## 4. 实际融合了什么

原始计算仍是 `v = beta*v + g`，Nesterov 时 `u = g + beta*v`，随后将 `u` 转 BF16 交给 NS。

| 路径 | 动量阶段 | NS 阶段 |
| --- | --- | --- |
| 原始 | 多次高精度逐元素操作，保存高精度 v | BF16 矩阵乘及逐元素运算 |
| 融合高精度 | 一个 EasyASC kernel 更新 v 并生成 BF16 u | 原生 matmul-add |
| 融合 HiF8 | 一个 EasyASC kernel 反量化旧 v、更新动量、生成 BF16 u、companding 并重新量化保存 | 相同的原生 matmul-add |

HiF8 融合路径把高精度动量中间量留在片上，不把整张临时 FP32 动量写回 HBM。首次初始化/切换仍使用一次原生编码。group=128、无补齐时，每个动量元素持久状态由 FP32 的 4 字节变为 `1 + 4/128 = 1.03125` 字节，约减少 74.2%；这只计算动量状态，不代表整网显存下降相同比例。

NS 保留原始 5 组系数、归一化、转置和 BF16 计算。二维/单 batch 使用已有 `torch_npu.npu_fused_matmul(..., fused_op_type="add")`；多 batch 使用已有 `torch.baddbmm`。238 的 CANN 9.1 对前一个接口的 batch>1 有限制，后者避免逐矩阵 Python 循环。官方实现入口：[FusedMatmul](https://github.com/Ascend/op-plugin/blob/master/op_plugin/ops/opapi/FusedMatmulKernelNpuOpApi.cpp)、[Baddbmm](https://github.com/Ascend/op-plugin/blob/master/op_plugin/ops/opapi/BaddbmmKernelNpuOpApi.cpp)。融合可以改变舍入点，必须看目标数据精度。

上段描述旧 `native_fused`。新增 `cann_scaled` 采用你提供的乘加与布局流程：`B=c*(A@A)+b*A`、`X=B@X+a*X` 的系数直接传为 alpha/beta。两者应作为不同实验组，不能沿用旧路径数据说明新路径已验收。238 已装好实际 `cann_ops_nn` 并完成同卡 NS／完整 Muon 微基准；新结果见 [量化掩盖说明](docs/MOMENTUM_OVERLAP.md)。A5 的训练 loss 和整步零增时仍待现场验收。

代码位置：`hif8_muon_dropin/kernels/` 是 EasyASC kernel；`runtime.py` 是后端调度；`ns.py` 是旧原生 NS 融合；`pangu_ns.py` / `scaled_matmul.py` 是新 NS 循环及厂商适配；`moun_companding_complete.py` 是实际替换文件。`scripts/generate_dropin.py --check` 可核对替换文件及你提供的 NS 参考副本。

## 5. 通信与 checkpoint

原有 TP/DP/HSDP、all_gather/all_to_all/mixed 分配逻辑继续沿用。可选 `communication.overlap_allgather_ns=true` 仅适用 `FsdpMuon + all_gather + TP=1`：等待当前 batch 后，提前发起下一 batch 的 AllGather，再计算当前 batch 的 NS，最后沿用原来的更新广播。这是调度重叠，不是 MC2 通算融合；尚未在真实多卡训练验证，不默认开启，也不承诺通信完全被掩盖。

checkpoint 会保存 q、FP32 scale 和 gamma/group/m 等编码元数据。加载时保护 q/scale，避免 PyTorch 按 BF16 参数 dtype 把 scale 截断。恢复同配置后继续原来的动量；切到 FP32 baseline 时会先反量化恢复状态。

- 压缩 checkpoint 不允许直接更改 gamma/group/m；先用 FP32 配置加载并保存高精度 checkpoint，再用新编码参数恢复。
- 旧 checkpoint 若有压缩状态却没有编码元数据，默认拒绝。只有确认旧编码参数完全一致时才启用 `checkpoint.allow_legacy_compressed=true`。
- HSDP 的 checkpoint 同步按实际 q/scale 长度和 dtype 分开打包，不把 scale 长度当作参数长度；它只在原有 checkpoint 同步入口调用，不给每步额外加这个 collective。
- 同拓扑加载是本版目标。真实 DTensor/HSDP checkpoint、框架分布式 checkpoint 引擎和改变 DP/TP 的重分片恢复仍需训练环境验证。
- 压缩动量不支持原代码的 `virtual_allocator`，会明确报错。

## 6. 怎么验收精度和耗时

先运行目标机自检；选择真实空闲卡，禁止在开发验证机 238 使用物理卡 0：

```bash
python -m unittest discover -s tests -v
python -m hif8_muon_dropin validate --physical-card 1 --output runs/smoke_01

# 可选：同卡 producer 与非分布式整段 Muon.step 微基准，保存全部有效样本。
python -m hif8_muon_dropin validate --physical-card 1 --output runs/bench_01 \
  --benchmark --benchmark-optimizer
```

验证工具固定同卡，每次调用之前同 stream 读写完整 256 MiB，flush 不计时；记录源码、映射、计数和干扰。计时每组 10 次预热、101 个样本、3 轮；新增稳定性场景默认连续 500 步且不恢复状态。精度阈值失败保留，最终退出码为 2。发现占用/干扰会等待或作废。新版区分 A5 与 A5PR，不跨 profile 宣称已验证。

整网建议从同一个初始 checkpoint、同一批数据、相同并行拓扑分别跑 `baseline`、`ns_fused_only`、`fp32_fused`、`hif8_fused`，最后单独测试 overlap：

1. `fp32_fused` 对 `baseline`：看已有融合本身的收益。
2. `hif8_fused` 对 `fp32_fused`：相同 NS/通信下看压缩动量的净开销。
3. `hif8_fused` 对 `baseline`：看最终实际是否增加整步时间。

同时记录 loss、梯度/更新偏差、optimizer step、完整训练 iteration、tokens/s、peak allocated/reserved HBM；多卡用最慢 rank 的时间。保留原来的 warmup 和数据加载边界，重复多轮，并把 checkpoint 保存时间单独记录。按前面的目标检查候选/基线是否不超过 1.03。微基准快不能直接推出整网快。

`scripts/compare_training.py` 可对已有 JSONL 或文本训练日志按 step 对齐，生成 loss 偏差汇总和逐步 CSV；加 `--plot` 可生成 PNG/SVG 曲线。它只处理日志，不需要改训练 loop。默认没有擅自指定 loss 通过阈值，真实训练结果仍为待验收。

所有组都用本包同一个替换文件。原文件中始终开启的 shadow 动量、cosine/norm 和 `.item()` 调试同步已从实验路径移除，避免用这部分调试开销制造加速比。

## 7. 回滚与打包

```bash
python -m hif8_muon_dropin.install \
  --optimizer-file /path/to/training/optimizer/muon.py --restore
```

回滚会校验备份和当前文件哈希。如果你安装后又编辑过优化器，工具会保留这些修改并拒绝覆盖。已经保存的 HiF8 checkpoint 应先通过本替换版加载为 FP32 并重新保存，再回滚到旧代码。

```bash
python scripts/release.py --verify
python scripts/release.py --archive
```

源码包包含配置、使用文档、原始文件、可重现补丁、EasyASC 源码和 SHA256 清单，不包含开发机的编译二进制、环境目录、SSH 配置、凭据或 HCCL 修复文件。离线机仍需预备 numpy/sympy/rich 等 Python 依赖及已有训练/CANN 环境。
