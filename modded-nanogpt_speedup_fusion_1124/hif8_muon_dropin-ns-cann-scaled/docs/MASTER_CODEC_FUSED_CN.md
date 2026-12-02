# HiF8＋INT16 master：融合接口与 delayed scaling

2026-11-18，v0.2.4。代码入口是 [master_codec.py](../hif8_muon_dropin/master_codec.py)，可执行调用例子是 [master_weight_fused.py](../examples/master_weight_fused.py)。这两个文件使用可安装的真实接口；旧 `reference_sources` 和小模型示例保留为历史数值参考。v0.2.4修正尾部统计累积和统计标量写回，增加融合FP32公平对照；更新后重新运行master安装/编译，旧库会被源码哈希检查拒绝。

## 1. 安装与运行

先激活训练原有 Python，并 source 与训练一致的 CANN 环境。A5 使用 `--target a5`；238 的 PR 使用 `a5pr`。安装不会更换 torch、torch_npu、CANN 或驱动，不搬运另一台机器的 `.so`。

```bash
git clone --branch ns-cann-scaled https://github.com/GuoHaoren/hif8_muon_dropin.git
cd hif8_muon_dropin
bash install.sh --python "$(command -v python)" --target a5 --master-only \
  --master-build-dir "$PWD/build_master"
export HIF8_MASTER_BUILD_DIR="$PWD/build_master"

# 自行确认物理卡1空闲；示例会核对逻辑卡映射和外部进程。
python examples/master_weight_fused.py --physical-card 1 \
  --scaling delayed --interval 10 --steps 30 --output runs/master_delayed
python examples/master_weight_fused.py --physical-card 1 \
  --scaling current --steps 30 --output runs/master_current
```

`--with-master` 可以在原 momentum/NS 安装时一并编译。`--master-only` 只交付下面的显式 master API，不能与 `--optimizer-file` 混用。现有 momentum/NS JSON 不会自动替换训练框架的 FP32 master。

源码或环境变化后重编译。构建清单 `master_build.json` 检查源码、CANN、Python、torch 和二进制哈希；运行时不会偷偷编译或回退到 Torch 参考实现。

## 2. split、merge 和更新到底融合了什么

| 调用 | 实际执行 | 调用数量 |
| --- | --- | --- |
| `split_delayed(w, scale=s)` | 原生 `torch_npu.npu_quantize`，随后融合计算 INT16 rho、保存原生 q 字节、tile amax 和状态标志 | 2 |
| `split_current(w)` | 本次 FP32 amax/scale 准备，再执行上面的 split | scale 准备＋2 |
| `merge(state)` | 解码 q、按 rho 选择上下 gap、补偿并除以保存的 scale，输出 FP32 | 1 |
| `update_delayed_` | 每块：融合 merge＋FP32 decay/add；原生量化；融合 rho＋q 写回＋amax | 每块 3 |
| `update_current_` | 融合 merge/update＋tile amax；小统计归约生成本次 scale；原生量化；融合 rho/写回 | 整个量化域 4 |
| `schedule.observe_` | 一核归约 tile amax、FIFO 写入、平均、生成未来 scale | 按策略 0 或 1 |

**HiF8 编码固定调用现成算子**：

```python
torch_npu.npu_quantize(w.reshape(1, -1), s.reshape(1), None,
                      torch_npu.hifloat8, axis=-1, div_mode=False)
```

输入保持 FP32，`s` 是乘法编码 scale。没有在自写 kernel 中重新实现 FP32→HiF8 编码，也没有先把 master 转成 BF16。kernel 中的 HiF8 cast 只用于读取现成 q 码点。split 是两次调用，不能宣称成一个 kernel。

q 保存为 UINT8 原生载体，rho 为 INT16；重建及更新是 FP32，NS 更新输入仍是原来的 BF16。rho 分母是 32768，使用双侧 gap，q=0 时 rho=0。有限 S1 域限定为 `abs(w*s)<40960`：此栈的原生量化在边界饱和，不能把该区间之外的行为说成与旧手写 Inf 规则等价。

`check=True` 会同步检查状态，适合加载和定位；热路径可在已有数值检查点汇总状态标志。计时时若开启检查，检查也属于成本。原生量化没有本包可用的 out 接口，因此存在瞬时 q 缓冲。

## 3. current scaling 与 delayed scaling

current scaling 必须先得到**本次更新后**完整量化域的 amax，再编码。它需要完整 FP32 临时空间，不能把每个 chunk 单独定标来冒充同一个 per-tensor 语义。

delayed scaling 用已经准备好的 scale 静态量化。默认每块最多 `2**24` 元素，复用约 64 MiB FP32 工作空间，另有每块约 16 MiB 的原生 q 临时量。不会常驻完整 FP32 master。128M 级大张量分块后仍共享同一个 scale。

最小的训练更新调用如下；`update_bf16` 是原优化器路由回来的 BF16 NS 结果。

```python
from hif8_muon_dropin import MasterCodec, DelayedScaleSchedule, choose_scale

codec = MasterCodec(device=weight_fp32.device)
s0 = choose_scale(weight_fp32, target_amax=15.)
state = codec.split_delayed(weight_fp32, scale=s0, check=True)
schedule = DelayedScaleSchedule(codec, s0, name="layer.weight",
    interval=10, history_size=1, target_amax=15., power_of_two=True)
del weight_fp32  # 框架也必须释放对应 FP32 backing，才真正省显存

# 每次成功 optimizer update；overflow/skip step 不执行、不推进调度。
codec.update_delayed_(state, update_bf16, scale=schedule.encoding_scale(),
    lr=lr, adjusted_lr=adjusted_lr, weight_decay=weight_decay,
    workspace=fp32_workspace)
schedule.observe_(state.partials)
# 此时发布 state.q / state.scale / state.version 及 writer-ready event。
```

`state.scale` 永远是当前 q 的实际编码 scale。`schedule.pending_scale` 是将来编码的候选；prepare/observe 都不能原地覆盖前者。GEMM 需要相应的逆 scale。每步即使不刷新 scale，也必须更新 q 和 rho。

原地更新前必须等旧 q 的前后向、recompute 和通信读完成；发布新版本后，消费流再等待对应 writer-ready event。统计调度事件不能替代这个权重生命周期依赖。

## 4. 按论文实现的调度规则

参考用户提供的 *Delayed Scaling Revisited: Robust 8-bit Training for Diffusion Transformers*，第3节、式(1)(2)、算法1及表1。

| 对象 | 论文配置 | 本包接口 |
| --- | --- | --- |
| 正向 A/W、QKV | DS interval=10，初始边界15 | `interval=10, history_size=1, target_amax=15.`；20是用户可选实验项 |
| 反向 dA、dO | 前128次 amax 的算术均值，初始边界224 | `interval=1, history_size=128, target_amax=224.` |
| 梯度历史预热 | 历史未满时 in-time/current scaling | `warmup="current"`，调用方必须提供当前 producer 的 tile 统计 |
| margin 搜索 | T=100；边界集合15/28/56/112/224/384/768 | `margin_search_due` 与 `search_margin_`；需框架在实际 I/O 窗口调用 |

论文表1的 cross-attention dA 初始边界是15，需给对应域单独设 `target_amax=15.`；不能把所有反向量一律固定224。

设 `a_t=max(abs(x_t))`。稳态第 t 步使用：

```text
mean_t = (a[t-128] + ... + a[t-1]) / 128
scale_t = 32768 / (margin_t * mean_t) = boundary_t / mean_t
q_t = native_quantize(x_t, scale_t)
本次 producer 顺便统计 a_t → 入 FIFO → 为 t+1 准备 scale
```

**平均的是每次的 amax，既不是所有元素的 absmean，也不是历史 scale 的平均，更不是 EMA 或历史最大值。** 式(1)排除当前样本；算法1伪代码先 push 再求 mean，时序存在歧义。本实现遵循式(1)及用户“这次给下次用”的要求：observe 位于本次量化之后。前128个历史样本形成后，第129次开始使用过去128次均值。

实现先把样本乘以有效样本数的倒数，再求和，避免有限FP32大值直接累加溢出。与独立NPU `mean` 对照时记录FP32归约舍入差异，控制量使用3e-6相对容差；master的原生q、INT16 rho及重建仍要求逐位一致。极端控制量测试包含128个约1e38的amax，不能生成Inf平均值或零scale。

论文普通 scale 使用直接除法，调度器默认 `power_of_two=False`。**HiF8＋INT16 master 仍需保留既有2次幂格式约束**，所以只有 master 示例显式设 True；此时得到 `2**floor(log2(boundary/amax_reference))`，这是 master 格式适配，不能称作论文普通 scale 完全相同的公式。

反向接口示意如下；这里的 producer 必须是真实生成 dA/dO 的算子，而不是读取 master 权重的更新算子。

```python
backward = DelayedScaleSchedule(codec, initial_gradient_scale, name="layer.dA",
    interval=1, history_size=128, target_amax=224., power_of_two=False)

# dA producer 同时写出 dA_partials；预热期仍需等它，稳态不用于决定本次 scale。
s = backward.encoding_scale(current_partials=dA_partials)
q_dA = torch_npu.npu_quantize(dA, s, None, torch_npu.hifloat8,
                             axis=-1, div_mode=False)
backward.observe_(dA_partials)  # 只影响以后
```

这里是接入时序示意，**没有自动替换第三方 Linear/FA backward kernel**。如果原 producer 不产出 amax，额外调用 `dA.abs().amax()` 仍会扫描完整 dA；必须把 amax 写入真正的 producer 或其既有量化遍历，才能省掉该扫描。每个张量、层、rank/scale 域各用一份历史，不能混用权重与梯度统计。存在梯度累积时，调用方应明确一次 FIFO 样本对应一次量化调用还是一次训练 step；若按训练 step，先汇总该 step 的 microbatch amax，再入 FIFO 一次。

### margin 搜索也是单独的成本

论文的 margin=`32768/boundary`，不同于本项目过去 companding 的参数 m。`search_margin_` 按式(2)使用本次全张量 amax，逐一做原生 HiF8 量化/解码，以 FP32 L2 重建误差选择边界。它实际包含7组候选计算、当前 amax 和一次主机取值同步。调用点应每100次观察触发，先搜索前向 A/W，再基于对应前向结果搜索反向量。

```python
if schedule.margin_search_due:
    diagnostic = schedule.search_margin_(available_full_fp32_tensor)
```

这是显式 I/O 调度接口；框架需要提供该完整张量及安全生命周期。论文报告可掩盖在 checkpoint I/O 中，本包没有自动创建这种窗口。只有实际训练 trace 证明确实重叠，才能把它记为被掩盖；不能从总 step 计时中删除。如果常驻只有 q/rho，搜索前重建完整 FP32 的内存与时间也要记入。

## 5. 新 amax 的开销放在哪里

master 更新已经需要读 FP32 中间结果。融合 kernel 在寄存器上顺便 abs/max，每8192元素写一个32字节统计槽，包含 amax 和状态，其他有效槽置零。

| 张量元素数 | 再扫描完整 FP32 的读取量 | tile 统计读取量 |
| --- | --- | --- |
| 62914560 | 240 MiB | 240 KiB |
| 125829120 | 480 MiB | 480 KiB |

后续一核 kernel 只读这些统计量及最多4 KiB的128样本FIFO，一次完成最终 amax、入队、均值、未来 scale。正向间隔10时只有边界步运行这次归约。反向每次更新FIFO，但不会再次读完整 dA/dO。

可尝试的流水是：bucket i 更新并发布 q → bucket i+1 的既有 NS/Cube 或通信开始 → 辅流归约 bucket i 的小统计 → 下一次使用 scale 前等待 ready event。`observe_(..., producer_ready=event)` 可在辅流调用；`encoding_scale()` 在消费流等待调度事件，也保护统计槽在复用前已被读完。

这是具备事件依赖的接口设计，尚非通信掩盖实测。统计仍消耗 Vector 和带宽，与其他 Vector 操作并行可能竞争；原生量化、rho 计算本身也仍有成本。延迟定标消除的是“先归约本次 amax 再量化”的稳态依赖，不能推出完整 iteration 零增时。

整网中还要保持三个顺序：

- 你当前先做 clip-grad=1，再进入 optimizer.step。真正的 master 更新必须等待裁剪与对应 NS 更新量，不能为追求重叠提前使用未裁剪梯度。
- 论文式 AllToAll 使用目的端后续算子的 delayed scale，提前异步交换这些小标量。跨 rank 共享一个量化域时，应先对同一次样本的局部 amax 做 MAX，再把一致的全局 amax 入 FIFO；不能先各自平均、再把平均值 MAX 当作同一算法。
- 如果不同 owner 分片独立定标，就保留各自的 scale/layout。不能把不同 scale 的裸 q 拼起来，交给只接受单个 per-tensor scale 的下游。统计通信可以给未来步骤准备数据，但本轮 q/scale/version 的 ready 依赖仍必须满足。

本包没有改写原 BF16 AllToAll 或接管目的端 scale 交换；这部分需在实际训练通信层按上述依赖接入，再用 max-rank wall 和 trace 验收。

## 6. 保存恢复与整网边界

保存 `{"master":state.state_dict(), "schedule":schedule.state_dict()}`。前者包含 q/rho/当前 scale/版本，后者包含未来 scale、FIFO、读写位置、观察数、边界与搜索周期。恢复分别调用 `codec.load_state_dict(...)` 和 `DelayedScaleSchedule.from_state_dict(...)`，不能重新从零填历史或把 rho 清零。

当前 master checkpoint 不保存临时 tile 统计，恢复后用保存的未来 scale/历史继续；不要用恢复时清零的临时统计重新定标。下一次正常更新会生成新统计。所有保存、q 发布和跨 stream 消费都必须等待对应 writer 事件。

训练框架的 FP32 backing 释放、梯度映射、q/逆scale绑定 Linear/GEMM、通信 owner 和 checkpoint 对接仍按 [整网交接](MASTER_WEIGHT_FULL_NETWORK_HANDOFF_CN.md)实施。本包没有把普通 FP32 Parameter 隐式改成 UINT8，也没有改变 NS、momentum 或集体通信语义。

## 7. 验证

```bash
python -m hif8_muon_dropin.master_validate --physical-card 1 \
  --build-dir "$HIF8_MASTER_BUILD_DIR" --output runs/master_validation \
  --steps 2000 --benchmark --numels 62914560 125829120
```

验证器固定同一健康物理卡，运行每个完整参考/候选调用前读写256MiB同stream缓冲，flush不计入耗时；记录设备映射、型号/HBM、源码哈希、逐样本数据与干扰监控。覆盖尾部、原生码点/中点、q/rho和重建一致性、连续状态、10/20步刷新、128历史、预热与保存恢复。发生外部干扰的整轮作废。

验证报告区分原生量化＋融合实现、eager数值参考和FP32 master路径。NPU数值通过只说明本机栈下接口正确，不代表真实训练 loss、A5现场或整网零增时通过。实际验收仍需 B1/B2 相同前后向、NS、样本和checkpoint下的长程loss、峰值显存、max-rank iteration wall及trace。

## 8. v0.2.3历史结果：与Torch eager更新比较

以下保留初轮原始测量。FP32控制的更新和amax准备由多个Tensor算子完成；这些数据说明当时两条实现的差异，不能独立证明压缩master优于同等优化的FP32 master。第9节补充FP32更新也融合之后的完整对照。

2026-11-18，238物理卡1，Ascend950PR_957b（28 Cube/56 Vector），工具报告HBM 131072 MiB，CANN9.2、torch/torch_npu2.10。所有对照同卡，每次完整调用前清256MiB缓存；三轮，每轮10次预热＋31个正式样本，无外部NPU进程干扰。[完整原始报告](validation_data/master_native_20261118/final/result.json)。

### 精度

| 检查 | 结果 |
| --- | --- |
| FP32输入、current与前一步scale的delayed更新各2000步 | q、INT16 rho、scale及FP32重建与独立原生量化＋Tensor参考逐位一致 |
| 2000步后，带rho重建相对独立FP32 master轨迹 | 两种模式相对L2均约1.673e-5，最大绝对差5.064e-8 |
| 当前q单独反量化的截面，相对同一FP32 master | 相对L2约2.621e-2；这不是另跑2000步的无rho训练轨迹 |
| 周期10/20、直接scale、128 FIFO和恢复 | 各512次观察；记录到的直接scale最大相对差约9.02e-8，master的幂次scale检查为逐位一致 |
| 128历史、大约1e38的有限amax | 130次观察无均值溢出，scale有限且正确 |
| 8种scale指数（-126至127）与759个q/rho组合 | 新旧kernel输出逐位一致，覆盖FP32次正规数；[边界报告](validation_data/master_native_20261118/final_scale_edges/result.json) |
| 安装包从工作目录外调用 | current/delayed各30步，保存恢复的q/rho/scale/版本/历史一致 |

这些是合成状态与控制量检查，没有真实训练loss验收。完整训练仍使用q-only前后向；不能因为重建误差小就声称loss不变。

### 耗时（毫秒，三轮所有正式样本均值）

| 元素数 | 定标 | Torch FP32更新＋原生HiF8量化 | 本包HiF8＋INT16更新 | 本包/控制 |
| --- | --- | ---: | ---: | ---: |
| 62914560 | current | 2.000 | 1.119 | 0.560 |
| 62914560 | delayed，10步刷新 | 1.434 | 1.043 | 0.727 |
| 125829120 | current | 3.894 | 2.122 | 0.545 |
| 125829120 | delayed，10步刷新 | 2.805 | 2.019 | 0.720 |

控制组是原有 `FP32 mul_ → add_ → torch_npu.npu_quantize`，current另含本次amax/scale准备；比较了扁平及2048行视图，并确认原生q字节一致。它是现有Torch更新的控制，不表示已经找到最快的融合FP32更新。本包delayed数据包括分块重建、FP32更新、原生量化、rho写回及真实10步调度。输入/state恢复与flush在计时外，NS和通信两边均未计入。

独立tile统计归约约34/37微秒，10步一次只摊约3.4/3.7微秒；上表完整调用还包括调度器自身开销。每100步的7候选margin搜索及checkpoint I/O未计入这个局部表，不能把它解读成完整论文训练流程的成本。

### 为什么增加rho计算还能快

最初直译的native量化＋补偿版本在125.8M探测中约9.1 ms，未达到目标。本轮利用master格式的数学性质作了两项改写：

1. rho归一化的半gap是2的幂，其倒数用精确FP32指数位构造，随后乘法；去掉每64元素一次昂贵的通用精确除法。
2. 重建时共用的scale也是2的幂；在每tile的向量函数中只算一次精确倒数，在循环内复用乘法。旧版次正规数输出逐位保留。

没有降低master精度，没有改原生HiF8编码。融合同时把重建、weight decay、更新和统计放进已有遍历，避免对应的多次Tensor中间结果。它改善的是本地计算与访问路径，尚未通过trace证明与HCCL/NS重叠，也没有整网零增时或A5/torch2.12现场结论。旧探测与作废记录保留在 [证据索引](validation_data/master_native_20261118/README.md)。

## 9. 公平对照：FP32更新也融合，并计入BF16转换

本节比较的共同终点是：保存下一步master状态，并生成本次前向可消费的连续HiF8 q。两边使用同一份BF16 NS update、相同FP32 decay/add顺序和相同量化域。初始FP32控制状态直接取压缩状态的FP32重建值，避免初始输入不同影响比较。

| 路径 | 完整计时范围 | 比较用途 |
| --- | --- | --- |
| Torch FP32 master＋原生量化 | FP32 mul/add、需要时的本次amax/scale、`npu_quantize` | 保留用户原有Torch实现对照 |
| 融合FP32 master＋原生量化 | 单kernel FP32更新/统计、需要时的小归约、`npu_quantize` | 与压缩master比较的主要B1基线 |
| 分块融合FP32 master＋原生量化 | 每块FP32更新/统计、原生量化及q复制；输出仍是完整连续q | 排除只有压缩路径受益于分块和缓存的问题 |
| 现有HiF8＋INT16 master | 重建、FP32更新、amax/scale、原生量化、rho及q写回 | B2压缩方案的完整成本 |
| FP32 master＋BF16 dynamic quant | FP32更新、FP32→BF16转换、`npu_dynamic_quant`生成q及scale | 额外探索；改变了量化输入精度和scale规则 |

融合 FP32 基线把原 Muon 的 weight decay、BF16 更新量累加和每个 tile 的 amax 统计合进一次 NPU kernel 调用，直接写回 FP32 主权重。Current scaling 再归约 tile amax 得到本次 scale。Delayed scaling 使用已准备好的 scale。随后两条路径都调用原生 `torch_npu.npu_quantize`，生成供前向使用的 HiF8 q。代码与构建独立放在 [master_fp32_kernel.py](../hif8_muon_dropin/experimental/master_fp32_kernel.py) 和 [master_fp32_build.py](../hif8_muon_dropin/experimental/master_fp32_build.py)，不改变现有momentum/NS后端。它同样经过FP32逐值对照，不能仅因为kernel数量少就认定更快或正确。

BF16探索路径保留真实FP32 master，只把送入量化的临时输入转成BF16：

```python
master_fp32.mul_(decay).add_(ns_update_bf16, alpha=alpha)
q, dequant_scale = torch_npu.npu_dynamic_quant(
    master_fp32.bfloat16().reshape(-1, 2048),
    dst_type=torch_npu.hifloat8, quant_mode="pertensor", dst_type_max=15.)
q = q.reshape_as(master_fp32)
```

238当前安装栈实测：FP32输入被dynamic接口拒绝，BF16输入可以生成原生HiF8字节。上面返回的是反量化scale；而master codec保存的是乘法编码scale。dynamic接口使用本次amax生成一般比例，master格式继续使用2次幂scale，所以这条探索路径不能直接替换现有q/rho/scale状态。精度报告分别列出BF16转换误差、相同scale下q变化比例和各自q-only误差，不把两种不同scale规则混成同一个误差来源。

上例要求元素数能被2048整除，`quant_mode="pertensor"`仍对整个张量使用一个scale。实测发现把超大输入变成`(1,N)`并使用pertensor会进入很慢的路径；改成2048列视图，或保持单行并使用pertoken，均保留一个全局scale，本轮两种写法的q与原始pertensor写法逐字节一致。这里没有把量化域改成每2048元素独立定标。

可复现完整对照的入口是 [master_compare.py](../hif8_muon_dropin/experimental/master_compare.py)：

```bash
python -m hif8_muon_dropin.experimental.master_fp32_build \
  --target a5pr --output build/fp32_control
python -m hif8_muon_dropin.experimental.master_compare \
  --physical-card 1 --master-build build/master \
  --control-build build/fp32_control --output runs/master_comparison \
  --numels 62914560 125829120 --state-steps 500 \
  --rounds 3 --warmup 10 --samples 31
```

上述target对应238的950PR。同事的A5应将构建target改为`a5`，使用现场torch/CANN重新编译并复测。`build/master`需先按第1节完成安装/构建；验证器不会自动编译。所有对照固定同一物理卡，输入恢复在完整256MiB同stream flush之前，flush不计时。报告保存源码/库哈希、映射、干扰监控、flush/call计数和逐样本数据。

报告的`component_*`仅用于解释耗时来源。正式结论使用完整更新入口的计时，BF16转换、动态定标和q发布不能移出边界。NS、通信、margin搜索和整网前后向不在这个局部测试中；仍需真实整网loss和max-rank iteration耗时验收。

### 9.1 同卡正式结果

2026-11-18，238物理卡1，Ascend950PR_957b，工具报告HBM 131072MiB，CANN9.2、torch/torch_npu2.10。每种shape/入口三轮，每轮10次预热和31个正式样本；以下为93个正式样本的NPU-event均值，单位毫秒。输入恢复和256MiB flush在边界外，其余上述完整路径都计入。完整报告同时保留同步host wall，物理卡映射、源码哈希、flush/call计数及外部进程监控均通过。[原始报告](validation_data/master_compare_20261118/evidence/master_compare_final_v12_card1/result.json)、[汇总](validation_data/master_compare_20261118/summary.json)。

| 元素数 | 定标 | 融合FP32更新＋原生量化 B1 | HiF8＋INT16完整更新 B2 | B2/B1 | B2增加 |
| --- | --- | ---: | ---: | ---: | ---: |
| 62914560 | current | 0.735 | 1.198 | 1.630 | +0.463 |
| 125829120 | current | 1.390 | 2.203 | 1.585 | +0.813 |
| 62914560 | delayed，10步刷新 | 0.668 | 1.155 | 1.728 | +0.486 |
| 125829120 | delayed，10步刷新 | 1.218 | 2.108 | 1.731 | +0.890 |

current行使用整域融合FP32控制；delayed行使用分块融合FP32控制，分块大小与压缩路径相同，q复制和10步调度都计时。报告保留整域和分块两个控制，不把分块后的q片段列表当作最终连续q。FP32控制的大shape更新与Torch参考逐值相同；同一初始master、update和scale下，B1/B2的本次q逐字节相同。

因此，初轮相对eager实现的加速包含融合优化的收益，不能归因于master压缩本身。以这套同样融合的B1作为控制，B2局部更新仍增加约0.46–0.89ms，**未达到不增时或1.03倍的目标**。这些是单张量局部数据，不能直接乘层数得到整网增加时间，也没有证明通信已将它隐藏。

### 9.2 转BF16再dynamic quant是否更快

采用2048列视图、pertensor全局scale，转换和动态归约均计时：

| 元素数 | Torch FP32更新＋FP32 current量化 | Torch FP32更新＋BF16 dynamic | 融合FP32更新＋FP32 current量化 | 融合FP32更新＋BF16 dynamic |
| --- | ---: | ---: | ---: | ---: |
| 62914560 | 2.017 | 1.654 | 0.735 | 0.985 |
| 125829120 | 3.932 | 3.322 | 1.390 | 1.890 |

相对原有多个Torch算子的current路径，BF16 dynamic约快18.0%/15.5%；但FP32更新和统计也融合后，保持FP32输入反而更快。这里BF16转换单项约0.340/0.595ms，而小统计归约已经融入高效FP32路径；不能只拿dynamic算子单项去替代完整更新耗时。

输入视图也会影响原生算子的执行路径。单独BF16 dynamic在`(1,N)+pertensor`上约3.372/6.719ms；相同全局量化域改成2048列后约0.284/0.526ms，单行pertoken约0.262/0.519ms。三种写法的q字节及全局scale检查通过。这些单项用于解释路径差异，上面的结论仍按完整更新＋转换＋量化计算。

### 9.3 精度与边界回归

下表均来自同一份本次更新后的FP32权重。q-only表示实际供前向使用的HiF8权重；q＋rho重建表示供下一步优化器使用的master，二者用途不同。

| 检查 | 62914560 | 125829120 |
| --- | ---: | ---: |
| 单纯FP32→BF16转换，相对L2 | 1.6594e-3 | 1.6589e-3 |
| 相同2次幂scale，BF16转换改变q的元素比例 | 3.0649% | 3.0652% |
| FP32原生量化，q-only反量化相对L2 | 2.64998e-2 | 2.65093e-2 |
| BF16 dynamic，q-only反量化相对L2 | 2.65442e-2 | 2.65290e-2 |
| HiF8＋INT16，单步master重建相对L2 | 4.0669e-7 | 4.0664e-7 |

BF16和dynamic同时改变了输入舍入与scale规则，所以仍需真实训练loss验收，不能由上面的q-only快照推出长期收敛。原FP32 master在这条BF16探索路径中没有被降成BF16保存。现有HiF8＋INT16生产路径继续使用FP32原生量化。

修订后的master库另在同卡完成current/delayed各2000步，与独立原生量化参考的q、rho、scale和重建逐位一致；相对独立FP32 master轨迹的最终重建相对L2约1.665e-5。新增非64对齐尾部、9个tile的归约、9/128历史窗口、无穷/NaN/饱和边界检查；最终对照还包含80组固定值尾部压力检查。[2000步回归](validation_data/master_compare_20261118/evidence/master_tail_fix_accuracy_v12_card1/result.json)。

本版修正尾部掩码累积和标量统计写回，并为FP32控制的UB复用补充MTE3→MTE2保护。修订过程的失败检查均留档，未混入最终均值；[验收及作废记录索引](validation_data/master_compare_20261118/README.md)。
