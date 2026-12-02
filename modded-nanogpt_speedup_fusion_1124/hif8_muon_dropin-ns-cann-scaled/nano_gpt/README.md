# nanoGPT 的 HiF8 Muon 融合接入

四份配置通过同一个入口启动 Track-3 nanoGPT。对比融合前后时，使用同一种动量格式的原生和融合配置。对比省显存方案的实际训练成本时，使用 FP32 融合和 HiF8 融合配置。

训练按原来的 12 轮 BF16 Newton–Schulz（NS）生成更新量，由参数的 owner 执行更新后 broadcast。融合接在动量更新和 NS 之间。

## 1. 目录怎么用

| 路径 | 用途 |
| --- | --- |
| `train_gpt_npu.py`、`run.sh` | NPU训练入口，支持 JSON 配置和命令行覆盖 |
| `muon_npu.py` | Muon 状态、后端选择、参数更新、checkpoint 恢复 |
| `hif8_codec.py`、`companding_accel.py` | 原生HiF8参考路径和原始Code256码表 |
| `configs/` | FP32原生 / FP32融合 / HiF8原生 / HiF8融合四组配置 |
| `validate_fusion.py` | 238 NPU逐位、持续更新、checkpoint、短模型loss检查 |
| `model.py`、`data_npu.py` | 原模型及FineWeb / 合成token读取 |
| `muon_mechanism_diag.py` | 原有机制诊断，默认关闭 |
| `reference/` | 原始CUDA训练脚本，作为对照源码 |
| `archive/` | 接入前原件、历史备份与notebook checkpoint，不参与训练 |

融合实现位于仓库内的 [运行时与构建入口](../hif8_muon_dropin/experimental/nanogpt_momentum.py) 和 [EasyASC kernel](../hif8_muon_dropin/experimental/nanogpt_momentum_kernels.py)。`archive/source_snapshot.json` 保存了原始文件哈希。

## 2. 具体融合了什么

原 nanoGPT 用两次 `lerp` 计算动量和送入 NS 的矩阵。

```python
m.lerp_(g.float(), 1 - mu)
u = g.float().lerp(m, mu)
update = newton_schulz(u)  # BF16，12轮，系数(2, -1.5, 0.5)
update *= max(1, rows / columns) ** 0.5
p.mul_(1 - lr * weight_decay)
p.add_(update, alpha=-lr)
```

新 kernel 沿用 CANN FP32 `lerp` 的分支和 FMA 舍入，分别传入 `mu` 和 Python 计算的 `1-mu`。

```text
旧 HiF8 q + FP32 scale ── Torch按组求scale立方根
         │
         ▼
一个 EasyASC kernel：Code256解码 → EMA lerp → Nesterov lerp
                      ├─ BF16 NS输入 → 原12轮NS → 原参数更新 / broadcast
                      └─ FP32立方 → BF16立方结果
                                           │
                                           ▼
                       官方 npu_dynamic_quant → q/scale写回
```

每次 HiF8 更新包括按组 `pow`、一个融合 kernel、一次官方动态量化，以及 q 和 scale 写回。

```python
q, scale = torch_npu.npu_dynamic_quant(
    cubed_bf16, dst_type=torch_npu.hifloat8,
    quant_mode="pertoken", dst_type_max=m,
)
```

FP32 融合对照把动量更新和 BF16 NS 输入生成合到一个 kernel。HiF8 压缩范围是 Muon 动量，模型中的 Muon 参数以 FP32 保存。

两条 HiF8 路径复用原有 Code256 表。它由原生 HiF8 单位 scale 解码后，按原实现生成 FP32 根码表。融合版在训练循环前加载库和初始化设备码表。

## 3. 安装、编译

在训练机激活原训练环境和对应的 CANN。nanoGPT 训练入口需要 Python 3.9 或更新版本。

```bash
git clone --branch ns-cann-scaled https://github.com/GuoHaoren/hif8_muon_dropin.git
cd hif8_muon_dropin
python -m pip install . --no-deps --force-reinstall

# A5 用 a5，950PR 用 a5pr。
NANO_TARGET=a5
NANO_BUILD="$PWD/build_nanogpt_$NANO_TARGET"
python -m hif8_muon_dropin.experimental.nanogpt_momentum \
  --target "$NANO_TARGET" --output "$NANO_BUILD"
```

构建完成后目录内应有 `nanogpt_momentum_build.json` 和 `.so`。换机器、CANN、训练 Python、TorchNPU 或融合源码后，在目标环境重新编译。再次构建时为 `--output` 指定一个新目录。构建器兼容 CANN 的 `ccec_compiler` 和 `tools/bisheng_compiler` 布局。

## 4. 四组开关与启动

以下命令使用刚设置的 `NANO_BUILD`。先用 `npu-smi info` 确认可用的物理卡。示例中的物理卡 2 在进程内映射为逻辑卡 0。

```bash
export ASCEND_RT_VISIBLE_DEVICES=2

# 原始 FP32 动量
bash nano_gpt/run.sh \
  --config nano_gpt/configs/fp32.json --out logs/nano_fp32

# 同算法的HiF8原生参考
bash nano_gpt/run.sh \
  --config nano_gpt/configs/hif8_native.json --out logs/nano_hif8_native

# HiF8融合
bash nano_gpt/run.sh \
  --config nano_gpt/configs/hif8_fused.json \
  --fused-build-dir "$NANO_BUILD" --out logs/nano_hif8_fused

# 公平的FP32融合对照
bash nano_gpt/run.sh \
  --config nano_gpt/configs/fp32_fused.json \
  --fused-build-dir "$NANO_BUILD" --out logs/nano_fp32_fused
```

`run.sh` 使用当前环境的 Python，也可用 `NANOGPT_PYTHON=/path/to/python` 指定。命令行覆盖 JSON。四份配置默认用合成 token 和小模型跑 4 步，供启动检查。

| 配置 | 持久动量 | 更新路径 |
| --- | --- | --- |
| `fp32.json` | FP32 | Torch lerp |
| `fp32_fused.json` | FP32 | EasyASC 融合 |
| `hif8_native.json` | HiF8 + FP32 scale | 原生量化、Torch 查表和 lerp |
| `hif8_fused.json` | HiF8 + FP32 scale | EasyASC 融合动量，官方动态量化 |

| 参数 | 含义 |
| --- | --- |
| `--state fp32/hif8` | 持久动量格式 |
| `--muon-backend native/fused` | 原生参考或融合producer |
| `--companding --gamma 3 --companding-impl code256_int32` | 当前HiF8融合要求的编码；其他gamma/算法使用native后端 |
| `--group-size 128` | 拉平分组；融合支持128或512 |
| `--muon-m 15` | 传给官方接口的 `dst_type_max`；默认15保留本nanoGPT原设置，可改224 |
| `--warmup-steps N` | 前N步更新保持FP32，第N步末编码，从下一步开始用压缩状态；0表示首步启用 |
| `--fused-fallback error/native` | 默认遇到不支持的shape/layout就报错；显式native允许回退并记录次数 |
| `--quant-diag-every 0` | 关闭额外的量化误差采样；非0会增加诊断计算与同步 |
| `--profile-optim` | 沿用原训练器的optimizer整体同步计时，会影响流水；不是单kernel计时 |
| `--attention-backend math` | 在原模型的 FlashAttention 报错时排查启动，正式对照使用默认的 `auto` |

比较 m=224、group 512 时，对原生和融合传同样的 `--muon-m 224 --group-size 512`。要在原生后端试 gamma=2.5，传 `--gamma 2.5 --companding-impl pow`。性能对照关闭 `MUON_MECH_DIAG_EVERY` 等旧诊断。融合入口把梯度转为连续 FP32，输出 BF16 NS 输入。计时应包括梯度转换、scale 求根和官方量化。

`fused_fallback=error` 有助于验收时确认没有静默回退。尾部不足完整分组、非稠密物理NPU格式等情况可选择native回退。逻辑 `is_contiguous()` 不等于物理NPU格式一定适合raw-pointer kernel。

已有训练循环也可以直接构造优化器。传入已放到 NPU 上的 Muon 矩阵参数，在所有梯度准备好之后调用。

```python
from nano_gpt.muon_npu import MuonNPU

muon = MuonNPU(
    matrix_params,
    state_mode="hif8", backend="fused", fused_build_dir=build_dir,
    companding=True, companding_impl="code256_int32", gamma=3.0,
    group_size=128, dst_type_max=15.0, quant_diag_every=0,
)

# backward 和原有梯度归约之后，每次更新将 step 从 1 开始递增。
muon.step(step_index=step)
```

## 5. FineWeb与多卡

正式数据不在这个文件夹里。提供原来格式的FineWeb GPT-2 uint16 shards；文件含256个int32头字段，magic为20240520、版本为1。绝对路径和glob均可使用。

```bash
bash nano_gpt/run.sh \
  --config nano_gpt/configs/hif8_fused.json \
  --fused-build-dir "$NANO_BUILD" --mode baseline \
  --train-glob '/data/fineweb10B/fineweb_train_*.bin' \
  --val-glob '/data/fineweb10B/fineweb_val_*.bin' --out logs/nano_fineweb_fused
```

baseline模式继续固定12层、维度768、head_dim128、长度1024、每步524288 tokens和10485760验证tokens。shape实验用smoke模式显式改参数。梯度归约继续SUM，原代码未加入全局clip，本次也不从PanGu带入clip或另一种梯度缩放。

多卡使用 `NANOGPT_NPROC_PER_NODE=2 ASCEND_RT_VISIBLE_DEVICES=5,6 bash nano_gpt/run.sh ...`，两种模式使用完全相同卡、数据和拓扑。Muon继续按排序后参数位置 `i % world_size` 分配owner，owner算NS和更新，再broadcast参数。本次没有新增通信压缩或通算融合；多卡HCCL和最慢rank耗时需要在目标训练环境验收。

## 6. checkpoint与输出

- 新checkpoint保存Track-3数学标识、gamma/group/m/码表实现。标准恢复会显式保持uint8 q和FP32 scale，BF16参数也不把scale或warmup动量截成BF16。
- 相同codec允许HiF8 native/fused互相恢复；改变gamma、group、m或码表实现先通过FP32状态转换。没有codec元数据的旧压缩checkpoint拒绝猜测；从原FP32 checkpoint分支。
- `--save-at K --stop-after-save` 保存模型、AdamW、每个rank的Muon、数据位置和RNG；`--resume-from /path/to/checkpoint` 恢复。`train_steps`和其他训练设置必须与checkpoint一致，避免改变原学习率日程；恢复时维持同一world size和rank分片。
- FP32 checkpoint切到HiF8时，调用 `quantize_loaded_fp32_state()` 显式编码已有动量，不清零。
- `resolved_config.json` 和 `settings.json` 保存实际配置，`metrics.csv` 保存 loss、动量状态大小和训练计时。`muon_runtime_rank<N>.json` 记录各 rank 的后端调用次数、回退原因和库哈希，`muon_runtime.json` 是 rank 0 的副本。

下面例子在第 2 步用融合版保存，再用同一 codec 的原生版走完 4 步。

```bash
bash nano_gpt/run.sh --config nano_gpt/configs/hif8_fused.json \
  --fused-build-dir "$NANO_BUILD" --train-steps 4 --save-at 2 --stop-after-save \
  --out logs/nano_save
bash nano_gpt/run.sh --config nano_gpt/configs/hif8_native.json \
  --train-steps 4 --resume-from logs/nano_save/checkpoints/step_2 \
  --out logs/nano_resume
```

group128的持久动量约为 `1 + 4/128 = 1.03125` B/元素，FP32为4 B/元素。这个减少量只指动量，不是整网峰值显存；融合还需要临时BF16立方结果、BF16 NS输入等工作区。

## 7. 接入验证

```bash
python -m nano_gpt.validate_fusion --physical-card 2 \
  --build "$NANO_BUILD" --stage all --steps 500 --model-steps 100 \
  --output /path/to/new_validation_directory
```

更新和数值对照在所选 NPU 上执行。每个检查调用前在同一 stream 读写 256 MiB，保存物理卡映射、源码和库哈希、调用及驱逐计数和干扰记录。可单独跑 `--stage original`、`math`、`optimizer`、`model` 或 `launcher`。

### 238 单卡结果

Ascend950PR 物理卡 2，`npu-smi` 报告 HBM 131072 MB。验证使用服务器已安装的 CANN 9.2.0-beta.2、torch 2.10.0 和 torch_npu 2.10.0.post4。

| 检查 | 结果 |
| --- | --- |
| 归档原版与整理后的原生版 | 10 组各 12 步，参数和动量状态逐位一致 |
| FP32/HiF8 原生与融合 | FP32 动量、HiF8 q/scale、BF16 NS 输入逐位一致，覆盖 group 128/512 和 m=15/224 |
| HiF8 连续更新 | 4 种配置各 500 步，按计划采样的 q/scale 和 BF16 NS 输入逐位一致 |
| 实际 optimizer 与 checkpoint | 16 组 FP32/BF16 参数、warmup 0/3 通过。融合 checkpoint 可通过原生配置续训 |
| 同初始权重、同 token 的 100 步短训练 | FP32 和 HiF8 各自的原生版与融合版每步 loss 逐位一致，四组 loss 均有限 |
| 配置启动 | 四份 JSON 均跑完 4 步，两个融合配置的实际融合调用均无回退 |

短训练用 1 层、dim 128、head_dim 64、序列长 16 的模型，HiF8 配置为 gamma=3、group 128、m=15。HiF8 相对 FP32 的每步 loss 绝对相对偏差均值约 0.140%，最大约 0.717%。A5 目标已做编译检查，FineWeb loss、A5 实机和多卡整步耗时待验证。

原始记录见 [NPU 数值验证](../docs/validation_data/nanogpt_20261123/validation_nanogpt_release_card2/result.json) 和 [启动、恢复记录](../docs/validation_data/nanogpt_20261123/cli_nanogpt_release_card2/result.json)。
