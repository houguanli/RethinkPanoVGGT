# 最小模型：HiF8＋INT16 master 是否必须离线处理权重

> 2026-11-18：本目录保留历史 Torch 数值/小模型实验，split/merge 不是新增融合实现。可安装的原生量化＋融合接口见 [master_weight_fused.py](../master_weight_fused.py)，调用和 current/delayed scaling 规则见 [MASTER_CODEC_FUSED_CN.md](../../docs/MASTER_CODEC_FUSED_CN.md)。

**不必单独做离线权重转换。加载原始 BF16/FP32 权重时，可以在启动阶段生成一次 `q/rho/scale`，然后直接训练。** 把同一个转换结果提前存成压缩 checkpoint 是可选项，主要用于省掉以后启动时的转换。它不会省掉每个训练 step 的 master 更新与重新编码。

这里给出可执行的小模型，演示这三条路径。它是独立示例，不会修改 `origin_code/optimizer.py`、`muon.py` 或启动脚本。

## 1. 实际模拟什么

模型是两层无 bias 的网络：`输入32维 → Linear(32,32) → tanh → Linear(32,8)`，权重形状分别为 `(32,32)`、`(8,32)`，共1280个参数。固定 teacher 生成训练/验证数据，两组训练使用相同初值、样本顺序、FP32 动量、BF16 五轮 NS、学习率、weight decay 和全模型 clip=1。

| 对照 | 持久 master | 前向与反向读到的权重 |
| --- | --- | --- |
| B1：FP32 master | FP32 `w`，另有计算用 q | `decode(q)/s` |
| B2：压缩 master | 原生 HiF8 字节 `q`＋INT16 `rho`＋FP32 `s` | 同样的 `decode(q)/s` |

**两组前向都只用 q，不把 rho 加回前向。** 这样 B2−B1 才是在隔离 master 保存格式的影响。这里没有用 FP32 前向作对照，因此 loss 差异不能解读为“整套 HiF8 训练相对全 FP32 的精度损失”。

为便于观察 autograd，这个示例把 q 的真实 HiF8 码点解码成 FP32 后调用普通 matmul；激活和反向矩阵乘没有进一步做 HiF8 量化。它验证权重格式、状态流和一个小模型的闭环 loss，**不验证原生 HiF8 GEMM 精度、融合加速、整网峰值显存或通信掩盖**。NS 是两组相同的 BF16 PyTorch 参考计算，**本例没有调用训练中的 CANN 融合 NS**；`origin_code` 中原有的 CANN 接入保持原样。

具体求导方式是把 `decode(q)/s` 作为本次前向的权重叶子，得到的梯度用来更新 master；不对离散量化舍入求导。

## 2. 三条加载路径

```text
A. 直接启动，不预转换
   raw_fp32.pt → 读入原始权重 → 统计 amax → 选 s0 → split → q0/rho0/s0
                                                            ↓
                                                         开始训练

B. 可选的提前转换
   raw_fp32.pt → 同一个初始化函数 → prepacked_step0.pt
                                         ↓ 下次启动
                              直接加载 q0/rho0/s0/历史
                                         ↓
                                      开始训练

C. 中途续训
   resume_midpoint.pt → q/rho/s + FP32 momentum + amax历史 + step/config
                                         ↓
                               从保存的下一步继续训练
```

A 和 B 调用相同的 `TinyMuon.from_raw(...)` 做转换，区别只是发生时间。恢复压缩 checkpoint 调用 `TinyMuon.restore(...)`，不会重新计算初始 scale，也不会重新把 rho 设为0。

本例先验证 A/B 的初始状态逐项相同，再让两者使用相同批次重放10步，比较 loss、q、rho、scale、动量和历史是否逐项相同。在训练中点保存状态，重新加载后再重放10步，检查同样的一致性。

原始 BF16 checkpoint 也可以作为启动来源：先在 NPU 转成 FP32，再走相同初始化。**只有已经量化的 q、却没有原值或 rho 的旧文件，不能恢复当初丢掉的 master 信息。** 对整网而言，应在原 loader 释放原始高精度权重前接入初始化；不需要先额外量化一次来获取 scale。

初始化也不要求所有 FP32 权重同时常驻 NPU：可按逻辑量化域/owner shard 加载、统计、split 后释放临时值。若一个域无法一次放下，需要先遍历求 amax、同步 scale，再遍历生成 q/rho；预转换文件可以省掉这部分重复启动工作，但不是算法必需的训练前置步骤。

本例在同一进程用固定批次验证保存后的状态重放。真实训练 checkpoint 还要由框架保存数据迭代位置、RNG、AMP scaler 和分布式布局；本例的 `TinyMuon.checkpoint()` 只承担模型权重与优化器状态，不取代这些框架职责。

## 3. 每一步仍必须做什么

```mermaid
flowchart TD
    Q[当前 q / s] --> F[forward / backward]
    F --> C[全局 clip=1]
    C --> M[原 FP32 momentum]
    M --> N[相同 BF16 NS]
    R[当前 q / rho / s] --> W[FP32 重建旧 master]
    W --> U[FP32 decay + NS update]
    N --> U
    S[之前收集的 amax 历史] --> E[提前准备本次编码 scale]
    E --> P[split 更新后的 master]
    U --> P
    P --> Q2[新 q / rho / s 同版本发布]
    U --> A[收集编码前 amax 供未来使用]
```

最小模型按顺序执行上述动作，方便看清数据依赖。真实融合算子应在片上逐 tile 完成重建、更新、split、amax 收集，避免把整张 FP32 master 写回显存。本例的 Python 参考实现会分配整张 FP32 临时值，不能据此给出融合后的耗时结论。

scale 是**编码乘数**：`q ≈ s*w`，前向用 `q/s`。每个权重张量各有一个 scale；history=16、interval=10、target_amax=15。更新前用已有历史准备编码 scale；旧 q/rho 仍用旧 scale 重建。新 q/rho 写完后一起发布新 scale，不能提前用新 scale 解释旧 q。

初始化只做一次；每个成功 step 的 `merge → update → split` 都要做。每步重新编码 rho 不等于忽略上一步 rho；上一步 rho 正是本步重建旧 master 的输入。该 master 算法不使用 momentum companding 的 gamma。

## 4. 代码与运行

`run.py`保留作最初的加载流程演示，使用参考NS。复核当前CANN NS与INT16精度时，请使用第7节的`diagnose_compensation.py --backends cann_scaled`，详见[本轮定位结果](INT16_DIAGNOSIS_CN.md)。

- [model.py](model.py)：训练流程、FP32/压缩 master 两种存储、加载保存。主要看 `from_raw`、`compute_weights`、`_commit`、`restore`。
- [codec.py](codec.py)：原格式 v1 的 split/merge 参考实现，从项目已有实现复制，保持其数学含义。
- [run.py](run.py)：三条路径的对照、checkpoint 重放、逐步 loss 和 NPU 检查。
- [check_shared_updates.py](check_shared_updates.py)：让两组接收完全相同的梯度和 NS 更新，单独观察 master 格式的累计误差；这组不计算训练 loss。
- [plot_loss.py](plot_loss.py)：使用 Matplotlib 绘制已保存的 NPU loss 数值。

在安装好该项目、torch/torch_npu 和 CANN 的目标环境，从仓库根目录执行。选择当时空闲的非0物理卡：

```bash
python examples/master_weight_minimal/run.py \
  --physical-card 7 --steps 2000 \
  --output /data/g84409744/hif8_master_minimal/new_run

# 可选：隔离 master 重建/更新误差，另选空目录
python examples/master_weight_minimal/check_shared_updates.py \
  --physical-card 7 --steps 2000 \
  --output /data/g84409744/hif8_master_minimal/new_shared_control
```

输出目录必须为空。脚本通过实际 PID 核对物理卡映射；所有数值在 NPU 计算，每个训练 step、初始化或检查调用前在同一 stream 清理256 MiB缓存，清理不计为训练逻辑。发现其他进程干扰则整次报告标记无效。这里不测耗时。

本轮238使用的命令如下，重跑时换一个空输出目录，并先确认卡7仍空闲：

```bash
source /data/g84409744/cann_ops_nn_install_20261104/env920.sh
cd /data/g84409744/hif8_muon_dropin_v022
/data/g84409744/cann_ops_nn_install_20261104/venv920/bin/python \
  examples/master_weight_minimal/run.py --physical-card 7 --steps 2000 \
  --output /data/g84409744/hif8_master_minimal/new_run_01
```

示例是 NPU Python 参考，不需要编译自定义算子。复制到其他环境时带上当前源码仓库和 `examples`，使用该机器匹配的 torch/torch_npu/CANN；它不依赖旧版本编译出的 `.so`。

输出文件：

| 文件 | 内容 |
| --- | --- |
| `raw_fp32.pt` | 原始权重；直接启动路径不依赖预转换文件 |
| `prepacked_step0.pt` | 可选提前转换的结果，含 q/rho/scale、历史、step=0、初始动量 |
| `resume_midpoint.pt` | 中点训练状态，含完整续训信息 |
| `compact_final.pt` | 最后一步的压缩训练状态 |
| `loss.csv` | 每个 step 两组训练 loss 和相对差异 |
| `result.json` | loss 汇总、状态比较、转换次数、NPU/软件信息、源文件哈希、flush计数和干扰监测 |

## 5. 仍需留意的算法边界

这里忠实保留格式 v1：量化到零码点时 rho 也为0。因此极小权重可能丢失。脚本用 `w=±2^-31, s=64` 展示这个边界，**不会把小模型能训练解释成所有数值都无损**。修改零码点的残差定义属于格式变更，本例没有悄悄修改。

整网还需要按现有逻辑量化域同步初始化 amax，并把 q 绑定到真实 Linear/MoE 消费者；未覆盖层保留原 FP32 master。checkpoint 要保存 scale、残差、历史、owner/分片与版本，改变 TP/EP/分片布局时需要相应重分片，不能直接套用本例的单卡加载。

对应的整网源码改造仍见 [MASTER_WEIGHT_INTEGRATION_CN.md](../../origin_code/MASTER_WEIGHT_INTEGRATION_CN.md)。本例不会自动完成那些框架改造。

## 6. 本轮实测

2026-11-09 在 238 的**同一物理卡7**完成两组2000步实验：工具型号 `Ascend950PR`，runtime 名称 `Ascend950PR_957b`，`npu-smi` 报告 HBM 131072 MB；CANN OPP/runtime 9.2.0，torch `2.10.0+cpu`＋torch_npu 2.10.0，实际数值均在 NPU 执行，HF32 关闭。它是950PR当前环境的证据，不能代替用户 A5＋torch/torch_npu 2.12 的验收。

两次均无监测到的其他进程干扰，训练/加载实验4094次调用和flush逐项配对，共享更新对照4116次配对。源文件、输出 checkpoint 和 CSV 哈希已核对；报告保留原始监测样本。

### 6.1 加载问题已经可以明确回答

| 检查 | 结果 |
| --- | --- |
| 直接从原权重启动 vs 加载预转换结果，初始状态 | q/rho/s、动量、历史、step 全部逐项相同 |
| 两种启动方法使用相同批次训练10步 | loss 和全部状态逐项相同 |
| 第1000步保存后重载，重放后续10步 | loss 和全部状态逐项相同 |
| 直接启动的初始化工作 | 2个权重域，各做1次初始 amax 和 split |
| 加载预转换结果的初始化工作 | 没有重新做初始 amax 或 split |
| 压缩版2000步更新 | 4000次 master merge＋4000次 split；每个权重域每步各1次 |

因此可以直接接原始 checkpoint 的加载流程做一次初始化；**不需要用户先维护另一套离线量化流程**。只有希望重复启动更快、或直接保存完整压缩训练状态时，才有必要保留压缩 checkpoint。这里的“更快启动”是省掉转换步骤的流程判断，没有单独计时启动耗时。

### 6.2 一个真实元素，直观看 q 和 rho 的区别

以下值来自 NPU 的初始化记录，`s=32`：

| 内容 | 实测值 |
| --- | --- |
| 原始 FP32 weight | `0.002855903934687376` |
| q 的原生字节编码 | `82`，这是位编码，不是数值82 |
| rho | `-9903` |
| 前向实际使用的 `decode(q)/s` | `0.0029296875` |
| 优化器用 q＋rho 重建的 master | `0.0028559044003486633` |

前向保留8bit权重精度，rho 帮助优化器保留更细的更新信息。清零 rho 后，当前前向输出逐项不变，但重建的 master 确实改变。

### 6.3 精度还不能宣布通过

| 项目 | FP32 master | HiF8＋INT16 master | 差异 |
| --- | --- | --- | --- |
| 初始验证 MSE | 0.3207314014 | 0.3207314014 | 0 |
| 第2000步验证 MSE | 0.0061355410 | 0.0065009850 | 相对 **5.956%** |
| 全程训练 loss | 全部有限 | 全部有限 | 平均相对差4.464%，最大31.889% |
| 闭环训练后的第一层 master | — | — | 相对L2 21.553% |
| 闭环训练后的第二层 master | — | — | 相对L2 13.254% |

两组都能下降、没有 NaN，并不等于 loss 精度达标。这里没有套用“千分之一”结论；单个小模型、单个种子也不足以给出整网精度保证。

另外让两组使用完全相同的外部梯度，FP32 动量逐项一致、经过相同 NS，再更新各自的 master。2000步后两层 master 的相对L2分别为 `6.338e-6`、`8.391e-6`，约 **0.000634% / 0.000839%**；初始化误差约 `4e-7`。这说明仅检查 master 重建误差很小，仍不足以保证闭环训练 loss 的偏差也小。量化边界、BF16 NS 与后续梯度反馈的具体贡献尚未拆开定位，不能凭这个对照直接归因于某一个环节。

当前结论是：**在线初始化和预转换文件的状态流已验证一致；省去离线步骤可行。完整方案的 loss 精度与“不增加整网耗时”仍未验收。**

![同q-only前向下的训练与验证loss，以及相对差异](evidence/train2000_v1/loss.png)

原始证据：[闭环训练报告](evidence/train2000_v1/result.json)、[每步loss](evidence/train2000_v1/loss.csv)、[共享更新对照](evidence/shared2000_v1/result.json)。图只渲染这些 NPU 计算出的数值，没有在 CPU 重算参考。

238 上对应目录：`/data/g84409744/hif8_master_minimal_20261109/train2000_v1` 和 `shared2000_v1`；源代码在 `/data/g84409744/hif8_muon_dropin_v022/examples/master_weight_minimal`。

## 7. INT16 补偿与输入一致性的进一步定位

补偿已经接入：[model.py](model.py) 的 `_commit` 每步先用旧 q/rho/scale 重建 FP32 master，再做 decay/add，然后写回新 q 和 INT16 rho；`merge_master` 不把结果降到 BF16。前向只读 q/scale，是 B1、B2 共同的计算路径，不能仅用“前向是8bit”解释两组之间的 loss 差异。

原示例让两组读取同一份 FP32 原始权重、同一个 batch/target。后续梯度由各自的当前计算权重产生，可能不同；这是闭环训练要观察的结果。上轮共享更新对照的 master 误差很小，但不能代替闭环 loss 验收。

新增 [diagnose_compensation.py](diagnose_compensation.py) 用于逐项检查，保持旧模型与 codec 源码不变：

| 对照 | 目的 |
| --- | --- |
| 两份相同 FP32 master | 每步 loss、master、q、动量和历史必须逐项相同，排除重复运行差异 |
| HiF8＋INT16 master | 检查每次 split 的局部重建误差，记录第一处 q、BF16 NS 输入、NS 输出分歧 |
| 仅初始化时重建一次，随后保持 FP32 | 判断极小的一次初始扰动是否也能改变后续轨迹 |
| 每步明确清零 rho 的负对照 | 验证 INT16 是否真正发挥补偿作用 |

所有对照断言初始 q 一致，并在每个训练调用后检查输入 batch/target 未被修改。分别使用原示例参考 NS 和用户提供的 CANN scale-add NS；两种 NS 不相互充当精度基准。另从完整码点表独立推导双侧 gap、最近舍入，检查 BF16 非零量化区间的重建；零码点已知缺陷仍单独报告。

```bash
python examples/master_weight_minimal/diagnose_compensation.py \
  --physical-card 7 --steps 2000 --trace-steps 64 \
  --backends reference cann_scaled \
  --output /data/g84409744/hif8_master_minimal/new_compensation_diagnosis
```

10122 的 `huawei` 账户已登录；它是不同的登录环境，旧目录不存在。本轮在 `/data/g84409744/hif8_master_diagnosis_10122` 新建工作区并重建同卡对照，结果与10118旧环境分别记录。

新环境的卡5已完成参考NS的2000步对照：初始 q 相同、10000次输入/target未改写检查通过、两份FP32基线2000步逐项相同。完整数据及CANN复核见 [INT16补偿定位报告](INT16_DIAGNOSIS_CN.md)。上轮5.956%仍保留为旧环境的观测值，不当作所有配置的固定精度损失。
