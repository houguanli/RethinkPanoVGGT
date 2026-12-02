# Modded-NanoGPT Track 3 #36 — Ascend CANN/TorchNPU 离线训练包

**这是一份面向用户科研实验的完整、独立、可上传运行的 Track 3 NPU 适配子项目，而不是整个 GitHub 仓库历史/records 的镜像。** 项目根目录为 `modded-nanogpt/`。不需要在 NPU 上 `git clone`，也不需要下载 Hugging Face 模型权重；模型从随机初始化训练。

- 官方项目：[KellerJordan/modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt)
- 选用版本：`records/track_3_optimization/train_gpt_simple.py`（Track 3 #36 / tuned Muon+AdamW baseline）。本包附有对应的 CUDA 源码参考文件及独立的 NPU 改写版本。
- **模型总参数：162,354,816；Muon 参数：84,934,656**（其余参数走 AdamW）。非标准 124M GPT-2，是 embedding 和输出头不共享权重的 Track 3 GPT。
- 官方完整配置：12 层、768 hidden、128 head_dim、词表 50304、sequence length 1024、每 step 524288 tokens、3250 steps、验证数据 10485760 tokens、Muon 12 次 NS。
- 目前**尚未在你的真实 Ascend NPU 上跑通**。已在本地 torch CPU 完成单进程、2 进程、4 进程 FP32 训练流程测试和 FP32 checkpoint 恢复一致性测试。HiFloat8 CANN 算子只能在你的 NPU 上验证。

## 0. 文件结构

```text
modded-nanogpt/
├── launch.sh                                 # 4/8 NPU 启动脚本
├── README_NPU_CN.md
├── LICENSE                                   # 上游代码 MIT 许可
├── requirements_npu.txt                     # 不覆盖 torch/torch_npu
├── records/track_3_optimization/
│   ├── train_gpt_simple.py                  # CUDA 原版数学/源码参考，不直接运行
│   ├── train_gpt_npu.py                     # 训练/验证、HCCL、日志、Checkpoint
│   ├── model.py                             # 对应官方 Track 3 网络
│   ├── muon_npu.py                          # 原版 Muon 数学 + FP32/HiF8 状态
│   ├── hif8_codec.py                        # 你的原生 Ascend HiFloat8 量化代码
│   └── data_npu.py                          # 离线 FineWeb shard / 合成数据读取
├── data/
│   ├── cached_fineweb10B.py                 # 在可联网 PC 上下载官方数据（可选）
│   └── fineweb10B/                          # 上传正式 .bin 数据到这里
├── tools/
│   ├── check_environment.py
│   ├── check_data.py
│   └── plot_results.py
└── logs/
```

## 1. 上传后首次执行（无需外网/训练数据）

你当前已安装 CANN + `torch_npu`，**不要运行官方 CUDA 项目里要求的 `pip install torch==2.11`**；不要升级/替换当前匹配的 PyTorch/TorchNPU。只需有 `numpy`（通常已存在）。

```bash
cd /path/to/modded-nanogpt
source /usr/local/Ascend/cann/set_env.sh
python tools/check_environment.py

# 4 卡小模型 + synthetic tokens，验证完整的训练/通信/优化器链路
bash launch.sh

# 8 卡 smoke
GPUS_PER_NODE=8 ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash launch.sh
# 如使用设备 4-7，采用下面的方式切换四卡：
# GPUS_PER_NODE=4 ASCEND_RT_VISIBLE_DEVICES=4,5,6,7 bash launch.sh
```

**默认 smoke 只有 2 层、128 hidden、synthetic tokens，4 个 step；绝不能把它的 Loss 当作正式基线。** 脚本不会运行 `rm -rf /dev/shm/*`，因为 `/dev/shm` 可能有别人的进程。

预期会生成：`logs/<run_name>_console.log` 以及 `logs/<run_name>/metrics.csv`。FP32 smoke 测试不需要 HiFloat8 算子。

## 2. 正式实验必须提供官方 FineWeb10B-GPT2 数据文件

数据不是简单的文本文件，也不是 PanGu 的内置数据格式。必须是**已经用 GPT-2 tokenizer 编码的官方 FineWeb uint16 `.bin` shards**：

```text
data/fineweb10B/fineweb_val_000000.bin
                   fineweb_train_000001.bin
                   fineweb_train_000002.bin
                   ...
                   fineweb_train_000020.bin
```

从能访问 Hugging Face 的另一台 PC 执行：

```bash
# 必须在可联网 PC 上完成；该 PC 需要安装 huggingface_hub
python data/cached_fineweb10B.py 20
# 之后将 data/fineweb10B 文件夹单独上传到 NPU 对应目录
```

数据来源：[kjj0/fineweb10B-gpt2](https://huggingface.co/datasets/kjj0/fineweb10B-gpt2)。20 个训练 shard 大约是 2B token（数 GB），对应 3250 step 的 1.70B token，**文件体积太大，不包含在代码 zip 里**。必须把数据单独上传。`tools/check_data.py` 能核查 header、文件数量和总 tokens。

`--mode baseline` 不会自动下载数据，缺失时会明确报错并退出，绝不自动退化到合成数据。

## 3. 在相同 NPU 训练完整的 FP32 Muon baseline

```bash
MODE=baseline STATE=fp32 GPUS_PER_NODE=4 \
  ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 \
  RUN_NAME=track3_fp32_seed1234 \
  PROFILE_OPTIM=1 bash launch.sh
```

`MODE=baseline` 锁定网络 12L-768D-50304 vocab、每 step 524288 token、验证 10485760 token，默认 3250 steps。为了降低 NPU 峰值显存，默认每卡 micro-batch = **8 条 1024-token 序列**。原版 CUDA 使用 64 条序列/卡进行 accumulation；改小 micro-batch 不改变全局 batch tokens、优化器公式，但会改变执行顺序、舍入和性能，**不是逐位复现**。

确认显存充足、想更接近原版可以设置 `MICRO_BATCH_SIZE=64`（world size 为 4 时须满足本地 128 序列可整除 64）。

调试阶段先跑：

```bash
MODE=baseline STATE=fp32 TRAIN_STEPS=20 VAL_EVERY=10 RUN_NAME=track3_fp32_debug bash launch.sh
```

**注意：修改 `TRAIN_STEPS` 会同时改变学习率衰减曲线，因此 debug loss 不可与官方 3250-step 基线直接比较。** 想只观察前 20 步且保持完整调度，建议用 `SAVE_AT=20 STOP_AFTER_SAVE=1`（仍为 3250-step schedule）。

## 4. 原生 Ascend HiFloat8 + Companding（没有 INT8 替代）

HiF8 版本复用你之前的 `hif8_optimizer_state_new.py`：

- `torch_npu.npu_dynamic_quant(..., dst_type=torch_npu.hifloat8, quant_mode="pertoken")`
- `torch_npu.npu_anti_quant(...)`
- 真实持久化状态：`uint8 HiFloat8 bit patterns + float32 group scales`；中间 FP32 momentum 只用于当前 step 的计算。
- Companding：`sign(x)*abs(x)**gamma`，反量化后取反函数。
- 代码会先做小规模 HiFloat8 preflight；若当前 NPU/CANN 不支持相应算子，**直接失败，不会静默回退至 INT8、FP8 或 CPU**。

```bash
# HiF8，无 Companding
MODE=baseline STATE=hif8 COMPANDING=0 GROUP_SIZE=128 \
  RUN_NAME=track3_hif8_g128_seed1234 bash launch.sh

# HiF8 + power Companding
MODE=baseline STATE=hif8 COMPANDING=1 GAMMA=2.0 GROUP_SIZE=128 \
  RUN_NAME=track3_hif8_g128_gamma2_seed1234 bash launch.sh
```

**FP32/HiF8 需要相同随机 seed、数据 shards、world size、micro-batch、训练步数、NS 数学和所有优化器参数**。只改 STATE 和 Companding，其他不改。

**本实现不需要也不会调用你 PanGu 使用的 `HIF8_MUON_CONFIG` / `hif8_muon_dropin` / EasyASC fused kernel。** 因为我们首先要做科学上受控的*状态存储量化*对照，不能同时更换 NS 或 momentum fused producer。如果你之后要做 kernel 加速，可单独增加另一个实验维度。

## 5. 最有说服力的同 checkpoint 分叉实验

1. FP32 Muon 以官方训练调度跑到第 375 step，保存所有 rank 的状态并停止：

```bash
MODE=baseline STATE=fp32 SAVE_AT=375 STOP_AFTER_SAVE=1 \
  RUN_NAME=branch_source bash launch.sh
```

2. 在同一个 FP32 checkpoint，继续 FP32 基线：

```bash
MODE=baseline STATE=fp32 RUN_NAME=branch_fp32 \
  RESUME_FROM=logs/branch_source/checkpoints/step_375 bash launch.sh
```

3. 从**相同 FP32 checkpoint** 分叉成 HiF8（切换时先量化已有 momentum）：

```bash
MODE=baseline STATE=hif8 GROUP_SIZE=128 COMPANDING=0 WARMUP_STEPS=375 \
  RUN_NAME=branch_hif8 \
  RESUME_FROM=logs/branch_source/checkpoints/step_375 bash launch.sh
```

4. HiF8 + Companding：

```bash
MODE=baseline STATE=hif8 GROUP_SIZE=128 COMPANDING=1 GAMMA=2.0 WARMUP_STEPS=375 \
  RUN_NAME=branch_companding \
  RESUME_FROM=logs/branch_source/checkpoints/step_375 bash launch.sh
```

Checkpoint 必须保留 `common.pt` 和所有 `rank0.pt` ～ `rank3.pt`；所有分支用相同 world size。不能把某一个 rank 的 state 复制到所有 rank，因为原版 Muon 是分片计算。

## 6. 日志、Loss 曲线和硬件统计

`metrics.csv` 包含：step、train tokens、train_loss、val_loss、同步 step 耗时、**所有 rank 汇总的持久化 Muon momentum 字节数**、rank0 NPU peak allocated bytes、rank0 首个矩阵的量化 Rel-L2、optimizer_step_ms（启用 PROFILE_OPTIM=1）。

```bash
# 若已安装 matplotlib，可以画 FP32/HiF8/Companding 的 Val Loss 比较图
python tools/plot_results.py \
 logs/track3_fp32_seed1234 \
 logs/track3_hif8_g128_seed1234 \
 logs/track3_hif8_g128_gamma2_seed1234 \
 --out logs/val_loss_comparison.png
```

- 全局 Muon FP32 动量理论持久化字节：84,934,656 * 4 = 339,738,624 bytes，约 324 MiB。
- 原生 HiF8 使用每 128 元素 1 个 FP32 scale，理论持久化约 85MB；数值以实际 CSV 为准。
- 注意统计的是 Muon momentum **状态**，而非训练总显存；真实峰值显存还含 BF16/FP32 参数、梯度、激活、AdamW 状态、CANN workspace、缓存和 allocator reserved 等。
- `optimizer_step_ms` 是调用 `adam.step()` + `muon.step()` 这段的同步耗时，包含多卡 broadcast 通信；开启后会使整体执行速度有所变化。

## 7. 已知差异、边界与注意事项

- **不能保证 GPU 官方 val loss = 3.2787 在 NPU 数值完全一致。** 我们希望曲线接近，但硬件精度、kernel、AdamW fused/eager 等差异会影响数值；论文必须以你在同一台 NPU 上跑的 FP32 baseline 为主要对照。
- 原版 CUDA 的 `@torch.compile` / `model.compile` 已移除，改为 eager 训练，模型数学形式保留。AdamW `fused=True` 改为 `fused=False`，以优先兼容当前 torch_npu。Muon 原有 `dist.all_gather` 被更保守的 owner-`dist.broadcast` 替换；数学不变但性能可能较慢。
- 原版没有固定初始化随机种子，本 NPU 版本固定 seed，增强可复现性。
- 原版支持 1/2/4/8 GPU，这里通过 `torchrun`+`hccl` 提供单机 1/2/4/8 卡运行路径；**没有在真实 CANN 上验证**。如果 NCCL/HCCL 环境不匹配，需要进一步适配。
- 只能将 `MODE=baseline` + 官方 FineWeb 数据 + 全部超参数一致的结果称为 Track 3 复现；synthetic smoke 不具有训练质量意义。
- 当前预训练 CUDA 参考文件是从公开 Track 3 简化基线整理的*源码参考复刻*，不是带 Git SHA 的完整上游代码归档；如需逐字 diff，请从官方原始 URL 获取对应 commit。
- `hif8_codec.py` 来自你此前提供的华为版权标注源码，**不属于 Keller Jordan MIT 许可范围**，在公开发布本代码包前需核对相应源码使用许可。

## 8. 快速排错

| 报错 | 解决方向 |
| --- | --- |
| 没有 `torch_npu` | 在现有 CANN 镜像中使用匹配版本，不要盲目用 pip 覆盖 Torch |
| `npu_dynamic_quant` / `anti_quant` 错误 | 检查芯片原生 HiFloat8 支持、CANN / TorchNPU API，先保持 STATE=fp32 |
| 训练 `.bin` 读不到 | 上传官方 FineWeb 预分词 shards 到 `data/fineweb10B/` |
| `OOM` | 优先把 `MICRO_BATCH_SIZE=8` 改为 4 或 2；不要改 global tokens |
| torchrun HCCL 卡住 | 检查 ASCEND_RT_VISIBLE_DEVICES、MASTER_PORT 是否冲突及其他进程 |
| Loss 和官方不完全一致 | 检查日志中的 vocab、tokens、NS、LR、micro-batch、AdamW/NPU 精度路径 |

## Reference

Jordan, Keller. *Modded-NanoGPT Optimization Benchmark* (2026), Track 3. [官方 README](https://github.com/KellerJordan/modded-nanogpt/blob/master/records/track_3_optimization/README.md). 作为研究适配包，应注明对 benchmark 的修改，包括设备后端、微批量、计算图、通信及优化器状态压缩。
