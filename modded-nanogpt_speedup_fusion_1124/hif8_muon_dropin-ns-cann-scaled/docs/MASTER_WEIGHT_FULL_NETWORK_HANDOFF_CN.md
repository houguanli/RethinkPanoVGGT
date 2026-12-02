# HiF8＋INT16 master weight：整网接入与验证交接

> 2026-11-18 更新：现在已有可安装的 `MasterCodec`、原生量化＋融合 split、单 kernel merge、current/delayed 更新和论文式 scale 历史调度。请先看 [实际接口与调用](MASTER_CODEC_FUSED_CN.md)；下面的旧 Kernel B / reference_sources 保留历史设计来源，不能代替新接口。训练框架注册表、FP32 backing释放、梯度映射、q发布和真实训练验收仍需完成。

日期：2026-11-11。读者：负责 PanGu 训练代码、Ascend 算子及整网验证的同事。

这轮只替换 master weight 的保存和更新方式：**原 FP32 momentum、原 CANN BF16 NS、梯度裁剪及通信数学保持不变；覆盖层改存 HiF8 q＋INT16 rho，前后向直接使用 q。** 目标是节省真实常驻显存，并让完整训练 iteration 不增加耗时。

先完成正确的串行接入，再加分桶流水。不要同时启用 HiF8 momentum、修改 NS 算法或更换梯度通信策略，否则无法定位精度和耗时变化。

**Master codec 已可安装和调用，整网仍需框架适配。** A5目标配置已有，A5现场验收、训练框架的master/梯度映射、q发布和外层checkpoint仍需接通。旧章节中的“拟新增”配置不能直接使用；实际split/merge/update与定标调用以 [当前接口](MASTER_CODEC_FUSED_CN.md) 为准。

阅读顺序：[完整流水](#training-pipeline) → [源码改动](#source-integration) → [算子接口](#kernel-contract) → [验证顺序](#bringup) → [验收表](#acceptance)。逐函数的详细设计见 [MASTER_WEIGHT_INTEGRATION_CN.md](../origin_code/MASTER_WEIGHT_INTEGRATION_CN.md)，本文是给实施同事的执行入口。

## 1. 目标、范围与当前交付状态

### 1.1 这轮改什么

| 部分 | 本轮策略 |
| --- | --- |
| 被覆盖矩阵的 master | FP32 → 原生 HiF8 q＋INT16 rho＋FP32 scale |
| momentum | 保留原 FP32 状态、更新公式和 Nesterov 语义 |
| NS | 保留同事提供的 CANN scale-add 路径及原 BF16 舍入、归一化和五轮系数 |
| 前后向 | 两个 HiF8 对照都用相同格式、scale 规则及算子的 q-only 权重；rho 不进 GEMM |
| unscale、非有限检查、global clip | 保留原有顺序；当前训练 clip-grad=1 |
| Muon 通信 | 保留实际配置的 AllToAll/TP/DP 路由；master 在本地 update 到达后提交 |
| 其他参数 | 不支持的层及 AdamW 分支先维持原 FP32 master，不强行压缩 |

“相同 q-only 权重”指计算格式和规则相同，并不要求两条独立训练轨迹后续的 q 永远逐位相同。

只覆盖**本来就以 HiF8 权重做计算、所有消费者都兼容且 owner 映射清楚**的矩阵。Norm、bias 等先不改；embedding、LM head、tied weight 必须逐个核对消费者。若为兼容某个消费者仍长期保留 FP16/BF16 权重，需计入显存和刷新耗时，不能沿用完整的省显存结论。

### 1.2 现在已有的东西和还缺的东西

| 项目 | 文件与当前状态 |
| --- | --- |
| 算法定义、舍入和双侧 gap | [IMPLEMENTATION_CN.md](../IMPLEMENTATION_CN.md)。保留历史实验，顶部已有适用范围说明 |
| NPU 张量参考编码/重建 | [clean_muon/master_weight.py](../reference_sources/master_weight/clean_muon/master_weight.py)，不是低开销训练路径 |
| 可安装的原生量化＋融合接口 | [master_codec.py](../hif8_muon_dropin/master_codec.py)，实际split/merge/current与delayed update入口 |
| 实际融合调用用例 | [master_weight_fused.py](../examples/master_weight_fused.py)，包含初始化、更新及保存恢复 |
| 已有 master 调用原型 | [clean_muon/hif8.py](../reference_sources/master_weight/clean_muon/hif8.py) 的 `initialize_master_weights` / `update_master_weights_` |
| 已有融合原型 | [easyasc_kernels/master_weight.py](../reference_sources/master_weight/easyasc_kernels/master_weight.py) 的 `master_hif8_commit`，即 Kernel B |
| 加载与连续训练示例 | [master_weight_minimal](../examples/master_weight_minimal/README_CN.md)，已做 NPU 上的状态流及输入一致性检查 |
| 原始训练代码 | [optimizer.py](../origin_code/optimizer.py)、[muon.py](../origin_code/muon.py)、[启动脚本](../origin_code/launch_pangu_hif8_dts_tp2ep2.sh)，本轮保持为原始参照 |
| master 整网适配器 | **待实现**：注册表、梯度映射、实际 low-precision tensor/quantizer 绑定、保存恢复 |
| master 构建与队列入口 | **新增显式接口**：[master_build.py](../hif8_muon_dropin/master_build.py)，支持a5/a5pr目标配置和独立构建清单；目标A5精度/性能验收仍需现场完成 |

单文件momentum/NS安装仍保持FP32 master；从v0.2.3起，`--master-only` / `--with-master` 提供独立显式接口。当前 [config.py](../hif8_muon_dropin/config.py) 仍拒绝 `master.storage != "fp32"`，安装成功不表示训练框架已释放FP32 backing。v0.2.4补充融合FP32公平对照并修正统计边界；更新源码后重新编译master库。

新接入调用 `MasterCodec`，旧 `clean_muon/hif8.py` 和 Kernel B 作为算法来源；不要整段替换为旧文件中的 momentum/NS 示例。真实训练的 NS 继续走原 CANN scale-add 调用，避免把旧示例的系数舍入差异一起带入。

目前也没有本方案的整网吞吐或 A5 训练收敛验收。小模型中 INT16 补偿有效，但闭环 loss 已出现可观差异；具体证据见 [输入一致性与补偿定位](../examples/master_weight_minimal/INT16_DIAGNOSIS_CN.md)。原 T6 使用重建权重前向，不能替代本文 q-only 前后向的验证。

## 2. 先准备四条对照路径

| 路径 | 计算权重/通信 | master | 用途 |
| --- | --- | --- | --- |
| B0 | 原 FP16/BF16 路径 | FP32 | 传统整网基线；若当前已经用 HiF8，则作为额外参照 |
| B1 | 真实 HiF8 前后向及相应参数同步 | FP32 | 压缩 master 的主要对照 |
| B2-ref | 与 B1 相同的 HiF8 路径 | q＋INT16；NPU 参考 merge/update/split | 先检查算法和框架接入；不拿它代表融合性能 |
| B2-fused | 与 B2-ref 相同 | q＋INT16；融合 commit | 检查融合一致性、显存及整步耗时 |

另做 B1 的独立重复运行，了解原训练的数值噪声。涉及 native 非确定算子的整网，先记录其正常重复差异；不能把不同随机数据的运行拿来判断压缩误差。

需要分开的结论：

- B1 相对 B0：HiF8 计算、量化和通信路径整体的影响。
- B2-ref 相对 B1：相同计算策略下，压缩 master 对闭环训练的影响。
- B2-fused 相对 B2-ref：算子融合是否正确，以及实现带来的性能变化。
- **B2-fused 相对最快有效 B1：master 压缩是否满足完整 iteration 零增时。**

所有路径保留同样的模型、初始化来源、数据顺序、batch/序列长度、梯度累积、LR、weight decay、clip、NS、拓扑和覆盖范围。B1/B2 使用相同的权重量化规则、初始 scale/history；之后每条闭环轨迹用自己的更新权重收集统计，不偷用另一组的 amax 来强制对齐。

## 3. 算法和状态约定

每个逻辑量化域保存以下状态；一个 packed MoE Parameter 可以包含多个域，具体以原 quantizer 为准。

| 状态 | 存储与用途 |
| --- | --- |
| `q_owned` | 每个 owned 元素 1B，原生 HiF8 **位编码**；不是普通 int8 数值 |
| `rho` | 每个 owned 元素 INT16 2B，留在 master owner，用于下一步重建 |
| `s_current` | FP32 编码乘数；正、有限、2 的幂 |
| `s_encode` | 本次更新后编码要用的 scale，与旧状态 scale 分开保存 |
| `version`、DTS history/计数 | 用于前后向、通信、保存恢复的一致版本 |
| `q_compute` | 模型实际读取的完整/本地计算权重；可能与 `q_owned` 共享存储，也可能需要 gather 后的独立 buffer |

非零码点的含义为：

```text
q_value = decode_native_hif8(q)
h       = gap_up(abs(q_value))/2，若 rho >= 0
          gap_down(abs(q_value))/2，若 rho < 0
master  = sign(q_value) * (abs(q_value) + rho/32768 * h) / s_current

前后向计算权重 = q_value / s_current
```

必须保持：

1. master 重建和更新是 FP32；禁止先转 BF16 再编码。NS 输出本身仍保持原有 BF16 舍入。
2. q 最近舍入、同距远离零；rho nearest-even，范围 `[-32768, 32767]`；分母为 **32768**。
3. 上下 gap 不对称；不能统一用一个间隙。
4. GEMM 对应的解码因子为 **`1/s_current`**，不是编码乘数 `s_current`。
5. 旧 rho 必须参与本步 merge，新 rho 每步重算。没有 momentum companding 的 gamma，也不沿用 momentum 的 group_size=128。
6. 格式 v1 对 `q==0` 设 rho=0，可能损失极小值；首版显式保留并统计。修复零区间属于格式升级，另行讨论，不能悄悄改格式再比较。

初始校准可用 `s = 2**floor(log2(15/amax))`，全零域取 1。已有训练若使用不同目标、非幂 scale 或不同 rounding，应先在 B1 中确认调整后的前向策略，再比较 B2；不要只给候选换策略。当前启动脚本的 history=16、interval=10 应作为核对起点，不自动证明原 weight quantizer 满足这些规则。

如一个量化域跨多个 optimizer shard，必须按实际 weight quantizer/参数同步拓扑取得共同 amax。独立专家和独立量化域不共用一个全网 scale。

<a id="training-pipeline"></a>

## 4. 初始化、单步训练与保存恢复的完整流水

### 4.1 加载：可以在线转换，不要求单独离线处理权重

```mermaid
flowchart TD
    A[加载权重或完整训练 checkpoint] --> B{有匹配的 q/rho/scale 训练状态?}
    B -- 有 --> C[校验格式和 owner 布局<br/>恢复 scale/history/version 及原优化器状态]
    B -- 无 --> D[保留原始 BF16/FP32 权重<br/>若有 optimizer FP32 master 则优先读取它]
    D --> E[按实际量化域校准 amax<br/>需要时在对应 shard group 做 MAX]
    E --> F[B1 保留 FP32 master<br/>B2 从同一原值 split 出 q/rho]
    C --> G[绑定真实 HiF8 q 与解码 scale<br/>按原拓扑完成参数同步]
    F --> G
    G --> H[核对初始 q、覆盖率和存储别名<br/>B2 释放覆盖层旧 FP32 backing 及临时源]
    H --> I[开始首个 forward]
```

- 从原始 checkpoint 启动时做一次校准和 split 即可；预转换只是可选的启动优化。
- 不能先把原始 FP32 权重量化到 q，再设 rho=0；这样丢掉了本来要保留的精细信息。
- 只有 model-only BF16 文件时，两组都从同一份 BF16 源开始；这不等于精确恢复原 optimizer FP32 master。
- 已有压缩训练状态要恢复其真实 scale/history，不能仅加载 q 后重新计算 scale。
- 释放高精度源前，确保所有初始化读、q 发布和必要状态迁移已完成；不要在 `high_precision_val`、flat buffer 或临时 Python 列表里长期保留整份 FP32 引用。

### 4.2 单步：先接正确的依赖，再做重叠

令本轮开始状态为 `S_t=(q_t,rho_t,s_t,version_t)`。`e_t` 是本次 commit 使用的编码 scale，来自之前已完成的统计。

```mermaid
flowchart TD
    A[本轮所有 microbatch<br/>forward/backward/recompute 读取 q_t 和 1/s_t] --> B[原梯度通信完成<br/>unscale/非有限检查与全局 clip]
    B --> C{本轮是否成功更新?}
    C -- 否 --> K[保留 q/rho/scale/history<br/>不推进成功更新版本]
    C -- 是 --> D[原 FP32 momentum/Nesterov<br/>产生原 BF16 NS 输入]
    D --> E[原 Muon AllToAll/TP 路由<br/>原 CANN NS 与 update 回传]
    E --> F[本地 owned update ready<br/>等待旧 q 读完、e_t ready]
    F --> G[融合 commit<br/>merge FP32 → decay/add → split<br/>输出 q_new/rho_new 和 partial amax]
    G --> H[发布 q_new 与实际编码 scale e_t<br/>通信 stream 等 q-ready event]
    H --> I[原参数同步完成<br/>下一轮读取 q_new 和 1/e_t]
    G --> J[按域归约 amax<br/>必要的 MAX → DTS history → 准备未来 e_next]
```

这里有两条分支：**q 的本轮发布**和**未来 scale 的准备**。delayed scaling 下，本轮 q 已用已知的 `e_t` 编码，不必等待它自己产生的 amax 来重新编码；但下一次使用未来 scale 之前仍须等待相应事件。

例如旧状态的 scale 为64、本次编码 scale 为128：先以64解码旧 q/rho，再以128编码新状态，新 q 的 GEMM 解码因子是1/128。后台准备了未来256，也不能把1/256配给这份 q。

若原训练坚持“用本轮更新后的精确全局 amax 立即编码本轮权重”，依赖就是 `更新 → MAX → 编码`。这时需要第二遍读取、重算或 FP32 临时缓存；不能声称仍是严格单遍融合。是否允许改为 delayed scaling 要在 B1/B2 共同确认。

### 4.3 前后向和重计算

- 前向权重直接取得发布的 native q/scale，不再从 master 重新量化，不把 rho 合入 GEMM。
- dgrad 使用对应前向版本的权重及其合法布局；wgrad 保持原梯度精度和累积策略。
- autograd/recompute 记录版本，不能读取被后台更新的“最新 scale”。本轮所有旧 q 消费者结束前，不得原地覆盖 q。
- 转置或 NZ/packed cache 按权重版本失效/重建，搬运和额外副本计入整步。如果 BWD 需要独立量化 recipe，先核对其来源，不能把它当普通转置。
- 多个 microbatch 复用同一权重版本；原量化 hook 若仍会修改权重 q/scale，必须为已发布权重旁路，否则会覆盖 commit 的状态。

### 4.4 保存、恢复与导出

| 场景 | 要做的事 |
| --- | --- |
| 完整训练 checkpoint | 保存 q/rho/current scale、格式版本、DTS history/计数、成功更新版本、域ID/owner/分片信息，以及原 FP32 momentum、其他优化器状态、scheduler、AMP、RNG 和数据位置 |
| 同拓扑恢复 | 恢复相同 q/rho/scale；重新建立实际 buffer 绑定，再继续下一步；不重新初始化 rho |
| BF16 模型导出 | 分块 `merge → FP32 → BF16`；临时数据写出后释放，常规前向不走这条路 |
| 改变 TP/EP/DP/量化域 | 显式重分片/迁移；旧 shard 的不同 scale 不能在 raw q 拼接后只留一个 |
| skip step | 不提交 master，不推进对应权重版本和 DTS 成功更新计数；所有 rank 保持原异常/collective 顺序 |

同时导出 BF16 模型不意味着日常训练需要常驻第二份 BF16 权重。仅保存 `q/s` 也不等于保存重建的高精度 master。

<a id="source-integration"></a>

## 5. 在现有训练代码里改哪里

以 `origin_code` 的普通 `Muon` 为第一落点。行号仅帮助定位，实施时按函数名核对；实际 factory 若选中其他 wrapper，需要在那个 wrapper 的真实 master 创建处改造。

| 接入位置 | 必须完成的改动 | 常见漏项 |
| --- | --- | --- |
| `optimizer.py` / `Float16OptimizerWithFloat16Params.__init__`，约846–984行 | B1 按原逻辑创建 FP32 master；B2 对覆盖项不创建 FP32 backing，登记 q/rho/owner 与参数身份 | 留一个同尺寸 FP32 Parameter 当“占位”，实际没有省显存 |
| 同文件 / `_copy_model_grads_to_main_grads` 及梯度收集、norm、clip | 统一 entries/decoupled-grad 映射，仍传原 FP32 梯度 | 按模型逻辑 BF16/FP8 dtype 把梯度或 momentum 降精度；压缩项漏进 clip |
| 同文件 / `step_with_ready_grads`、`_copy_main_params_to_model_params` | 覆盖项使用 commit 发布的 q，跳过旧的重复 main→model copy/量化；未覆盖项走原路径 | 删除 copy 却没有绑定 metadata，forward 读取旧 q |
| 同文件 / save/load、DCP、高可用导出 | 保存/恢复真实压缩状态及 owner，保护原 FP32 optimizer state dtype | 只改内层 Muon state_dict，外层仍要求完整 FP32 master |
| `muon.py` / `_update_muon_momentum`，约329行 | 公式、状态和 BF16 NS 输入不变；只改梯度取值接口 | 在 master 实验中误开旧 HiF8 momentum |
| 同文件 / `_apply_newtonschulz_update_per_buffer`，约977行 | 保留 NS、reshape 和 TP/DP slice，在本地 decay/add 位置切换 commit | 直接用全 NS shape 更新 owner shard，或由 shard shape 重算 Muon LR |
| 原 low-precision tensor、Linear/MoE quantizer | 消费 publisher 的 native q、1/s 和版本，维护原 layout/cache | 新加一个 Python `_q` 字段，但真实 GEMM 并不读取它 |
| 原参数 buffer / `start_param_sync` | q 输出尽量直接落到 owned send/gather view；维护原 collective 顺序 | 私有 q→发送 buffer→模型再拷两遍；或 buffer 复用把旧 master q 覆盖 |
| `ChainedOptimizer.step_with_ready_grads`，约1762行 | 先复用已有子优化器完成后启动参数同步的位置；更细 bucket 重叠后加 | 默认 child0=dense、child1=expert，或假定 overlap 开关已打开 |

建议新增一个 master registry 负责状态，避免将 `(q,rho,s)` 伪装成原 `main_param` Tensor。覆盖项和未覆盖项用显式 entries 配对；不能删掉旧 FP32 列表的一部分元素后继续原来的等长 `zip`。

拟改的 Muon 末端仅表达对接位置，**`master_registry` 是待实现对象**：

```python
# 原 NS、TP/DP 切片或 AllToAll 回传已经完成。
if master_registry.owns_weight_update(p):
    master_registry.commit_muon(
        optimizer_param=p,
        local_update=update,             # 原 BF16 owned update
        decay=1.0 - lr * weight_decay,
        alpha=-adjusted_lr,              # 仍由完整 NS 矩阵 shape 计算
    )
else:
    p.data.mul_(1.0 - lr * weight_decay)
    p.data.add_(update, alpha=-adjusted_lr)
```

B1/B2 通过共同 publisher 发布计算 q，覆盖项不再执行第二次旧 copy。两个原始 Python 文件不足以完成实际绑定：还需要训练环境里的 low-precision tensor/quantizer、optimizer factory、分布式 buffer、Linear/grouped Linear 和 checkpoint 入口源码。详细契约见 [原设计第5–9节](../origin_code/MASTER_WEIGHT_INTEGRATION_CN.md)。

<a id="kernel-contract"></a>

## 6. 融合算子怎么接

**当前实现入口**：使用 [MasterCodec](MASTER_CODEC_FUSED_CN.md)，其delayed更新为“每chunk融合重建/更新 → 原生量化 → 融合rho/写回”，支持尾部；当前统计槽所有lane有定义，包含状态。以下6.1–6.2保留最初单kernel原型与整网ABI设计，所列旧限制不等于新接口限制。跨参数worklist、跨rank归约与参数通信绑定仍属框架适配。

### 6.1 复用 Kernel B，先补齐目标环境契约

现有调用原型是 `clean_muon.hif8.update_master_weights_(..., kernel=...)`；`kernel=None` 会创建完整 FP32 临时 master，仅用于参考。已有 `master_hif8_commit` 在一次 Vector kernel 中融合：

```text
读取旧 q/rho → 直接重建 FP32
→ FP32 decay → 按原 add(alpha) 语义更新
→ 收集未量化权重的 tile amax
→ 原生 HiF8 最近舍入 → 按新 q 的双侧 gap 编码 rho
→ 写回新 q/rho 和 tile 统计
```

这不是把整段 Muon/NS 融合成一个 kernel；还需要小统计归约、必要的 MAX、权重发布和参数同步。也不需要重写现有 CANN NS。

旧原型限制必须先处理：

- 源码固定 `easyasc.a5pr`；用户目标是 A5、CANN9.2.0、torch/torch_npu2.12.0，以目标机现场信息为准。本地重编 host bridge 和 device kernel，不能复制旧 `.so`。
- 原 wrapper 只接受非零、128倍数、同 shape/device 的连续 q/rho/BF16 update。kernel 内 `count//64` 不处理任意尾部；补齐 mask/padding 并测试 owner offset，不能漏更新尾部。
- tile=8192，统计每 tile 一个32B slot，**只有 lane0 定义**。原布局应读取 `partials.reshape(-1,8)[:,0]`，不能对8个 lane 一起取 max。
- 原型可能在每次调用分配 `amax_out`；正式路径初始化时预分配 worklist、统计、事件和 scratch。
- 现有 [queued_launch.py](../hif8_muon_dropin/queued_launch.py) 只接两套 momentum producer。需新增 master 的 TorchNPU 队列绑定和 storage `record_stream`；不能以 Python launch 返回作为设备已完成的证明。
- 检查 BF16/HiF8 cast 与 packed store 的 mask lane 类型、精确除法/指数缩放、MTE3→MTE2 双缓冲复用依赖。旧 momentum 的修复不自动覆盖 master 源码。

### 6.2 正式 commit 的最小输入输出

以下是需要实现并固定的 ABI，不是已发布的 torch_npu API：

| 输入/输出 | 契约 |
| --- | --- |
| 旧 `q_owned`、`rho` | 连续 UINT8 原生 HiF8 carrier、INT16，owned 长度和地址明确 |
| `s_decode`、`s_encode` | 各域独立的 FP32 正2次幂；整个 kernel 期间不覆盖旧 slot |
| `update` | 原 NS 路由返回的本地 BF16 更新；不改变其已有舍入 |
| `decay`、`alpha` | 匹配原 FP32 mul、add(alpha) 顺序，不能随意合成另一个舍入表达式 |
| descriptors | 域ID、owner offset、长度、layout、scale 索引、合法写入范围；静态部分提前准备 |
| 新 `q_owned`、`rho` | 满足生命周期时可原地更新；q 尽量直接写原参数发送 buffer |
| `partial_amax`、status | amax 来自编码前 FP32 更新值；有效 lane、尾部、非有限处理有定义 |
| ready event / version | 消费 stream 等写入事件后才能读相应状态；checkpoint 不能抓取混合版本 |

首版先支持已确认的 Muon BF16 update。以后覆盖 AdamW，应保留原 m/v、eps、bias correction 和 FP32 更新语义，新增对应分支，不能把 AdamW 更新强转 BF16 来套这个 ABI。

多专家/多参数采用批量 worklist，减少小 launch；**合并 launch 不合并量化域**。状态错误/溢出接原训练异常路径；原地状态写坏后不能继续“回退原 FP32”，也不能只调整 scale 假装恢复。

### 6.3 amax 与 scale

现有 `MasterCodec.scale_from_partials` / `DelayedScaleSchedule.observe_` 可在本地归约tile统计并准备scale。跨rank的稳定域ID打包与 `AllReduce(MAX)` 仍由训练通信层接入；rho不参与。独立域无跨shard需求时不新增collective。

`MAX` 不能并进梯度的 `SUM`；两者依赖和算子都不同。首次接入先保持串行且正确，再通过 delayed scaling 和批量统计减少暴露等待，不在每个域调用 `.item()` 或全卡同步。

## 7. 如何逐步加入计算与通信重叠

### 7.1 首版串行流水

先用原训练顺序跑通：全局 clip → 原 momentum/NS/路由 → 本地 master commit → 发布 q → 原参数同步。B1/B2-ref/B2-fused 都能正确加载、训练、保存恢复后，才加新 stream。

### 7.2 第二版按 bucket 重叠

前一个 bucket 的本地 NS update 返回后，允许其 master commit 与后一个独立 bucket 的 NS 重叠：

```text
时间 ─────────────────────────────────────────────────────────→
原 NS/路由：       [NS/update A] [NS/update B] [NS/update C]
master stream：                 [commit A]   [commit B]   [commit C]
参数通信：                         [sync qA]    [sync qB]    [sync qC]
统计/scale：                       [A统计 → future scale]  ...
下一轮消费者：                    每个 bucket 只在其 q 同步完成后读取
```

这是依赖示意，方框长度不代表实测时间，三行也不保证能完全并行。master 主要用 Vector，NS 主要用 Cube，但 NS 的归一化/其他处理也用 Vector，二者和 HCCL 都可能争用 HBM。必须以整步结果及时间线判断是否获益。

| 消费动作 | 必须等待 |
| --- | --- |
| commit A 读取/覆盖旧 q | 所有前后向/recompute/通信对旧 q 的读取结束 |
| commit A 使用 update | 对应 NS 和 update 回传/切片完成 |
| commit A 使用编码 scale | 本次 `s_encode` 已准备好 |
| 通信读取新 qA | commit A 的 q-ready event |
| 下轮 forward/dgrad | 对应完整计算 q 同步完成，scale/version 匹配 |
| 下次 commit | 上次 q/rho 写完，旧 scale slot 仍有效 |

进一步重叠需满足所有 rank 相同的 bucket/collective 顺序和 owner 映射。不能因为本地空 shard、未覆盖参数或未参与某个专家，就随意跳过其他 rank 会调用的 collective。

### 7.3 哪些窗口不能直接拿来掩盖

- 同一个 bucket 的梯度在 global clip 前尚未最终确定，不能提前完成其权重更新。最多预取旧状态，不能越过 clip/overflow 门控。
- 本 bucket 的新 q 同步依赖自己的 commit，无法与自己的生成同时开始；可与其他 bucket 的计算重叠。
- Muon 的 NS 输入/更新方向 AllToAll、MoE token dispatch/combine、参数同步是不同通信，不因都叫 AllToAll 就可以混用 buffer 或交换顺序。
- 如原来已经启用 `fp8-param-gather`，B2 相对 B1 不会再把同一份 q 通信减半。rho 留 owner；owner 迁移走 optimizer-state 路径。

对比至少记录“新重叠关闭/开启”两档，并对 B1 也应用合法的公共调度优化。不能用刻意串行的 B1 与充分流水的 B2 宣称压缩零成本。

<a id="bringup"></a>

## 8. 配置、构建与试跑顺序

### 8.1 开工前先确认这些事实

1. 实际训练选择的 optimizer factory/wrapper、子优化器顺序及参数同步开关；不要从启动脚本猜 owner 分片。
2. 哪些层实际消费 HiF8、真实量化域/rounding/DTS 规则、FWD/BWD layout，以及 q/grad buffer 是否复用。
3. A5 的实际型号、CANN/torch/torch_npu/Python、加载的 `cann_ops_nn` 及库路径；与开发机旧 950PR 证据分开记录。
4. 每域 owned offset/长度、同步 group、是否有 padding/tied consumers、哪些参数明确跳过。

`origin_code/launch_pangu_hif8_dts_tp2ep2.sh` 开头有 `rm -rf /dev/shm/*`。先复制为独立实验脚本，去掉这种全局清理并检查资源、数据、输出路径；不要直接在共享机器执行原脚本。

### 8.2 配置契约：实施后才可使用

下面描述**待扩展的配置**。当前包会拒绝这些新键，不能直接复制后声称已切换：

```json
{
  "master": {
    "integration": "pangu_hif8",
    "storage": "hif8_int16",
    "format_version": 1,
    "target_amax": 15.0,
    "scale_policy": "delayed_pow2",
    "scale_interval": 10,
    "amax_history_len": 16,
    "coverage_policy": "existing_hif8_muon_matrices"
  }
}
```

先让 schema/parser/registry 实现这些字段并输出有效配置。B1 仅将 `storage` 设为 `fp32`，使用相同 integration 和 q publisher；B2-ref/fused 的后端选择另行在实现中明确。不要复用旧 `momentum.backend="fused_hif8"` 来开启 master。

本轮 momentum 保持 original FP32，或 B1/B2 共用同一个已验收 FP32 融合实现；原 `--use-fused-muon` 仍控制训练工程提供的 CANN NS。不要在这个接入中同时更换 NS 后端。

### 8.3 构建顺序

1. 在目标训练 Python/CANN 中增加 target-aware master 源码、build identity、算子注册和队列入口；构建在训练前完成，step 内不编译。
2. 将 kernel、codec、queue bridge、adapter 和编译选项 SHA256 写入构建报告，核对目标 A5 与运行时版本，不复用 PR 二进制。
3. 单独验证 CANN scale-add 的真实 `alpha/beta` 行为，沿用现有 capability probe；通过后让 B1/B2 共同使用它。
4. 先单域、固定 scale、连续 BF16 update，比较 B2-ref/fused；再测多域、尾部、offset、scale切换、非有限值和 stream 依赖。
5. 全部通过后再接框架；“编译成功”不能替代设备数值与整网验证。

现有 `install.sh --target a5 --rebuild` 只构建已集成的 momentum kernel，**尚不完成第1步的 master 扩展**。不要用该命令的成功输出代替 master 构建报告。

### 8.4 当前可运行的诊断命令

以下只复现现有最小模型，帮助理解加载、补偿和误差；不启动整网，也不证明 master 融合性能。需在238 NPU的现有 torch_npu/CANN 环境中执行，`cann_scaled` 还要求匹配的 `cann_ops_nn`。

```bash
cd /path/to/kda_hif8/hif8_muon_dropin
npu-smi info

# 先由现场检查选一张健康且空闲的非0物理卡，并设置 HIF8_TEST_CARD。
# 逻辑0可以是映射后的非0物理卡，必须从运行报告核对映射。
: "${HIF8_TEST_CARD:?请先选择空闲的非0物理卡}"

python examples/master_weight_minimal/diagnose_compensation.py \
  --physical-card "$HIF8_TEST_CARD" \
  --output evidence/master_diag_bf16_2000 \
  --steps 2000 --trace-steps 64 \
  --backends cann_scaled --initial-source bf16_checkpoint
```

输出目录必须是新的空目录；重新跑时换目录保留原始证据。脚本设置可见设备后内部使用逻辑 `npu:0`；不得绕过物理卡映射检查。这里的 `bf16_checkpoint` 是将同一份初值舍入为 BF16 来模拟加载来源，并非读取同事的整网 checkpoint；更新仍是 FP32。

需要观察 `result.json`、完整 loss CSV 和首次 q 分歧，不是看到 `COMPENSATION_DIAGNOSIS_COMPLETE` 就认为训练无损。换成 `--initial-source fp32_random` 可检查任意 FP32 初值的初始重建差异。实际 A5 整网仍需在目标栈独立验证。

### 8.5 从单卡到整网的执行顺序

| 阶段 | 运行内容 | 进入下一阶段的条件 |
| --- | --- | --- |
| A | 源码/owner/消费者审计、B1 接 publisher | B1 接入前后语义一致；覆盖和 storage 报告清楚 |
| B | 单卡 B2-ref，串行，无新增重叠 | 初始化、梯度、clip、q 消费及保存恢复正确；数值分歧可解释 |
| C | 单卡 B2-fused | 对同输入状态/update/scale，符合格式参考；tail/queue/异常测试通过 |
| D | 少量 rank 的真实原生 HiF8 FWD/BWD、原 TP/EP 路由 | 无混版本/死锁，所有 owner 更新正确，完整恢复后可连续训练 |
| E | 真实目标拓扑，B1/B2-fused，关闭新增流水 | 得到 loss、峰值显存和完整 iteration 基线，不漏 wrapper/同步尾部 |
| F | 同拓扑打开分桶重叠 | 数值等价于对应串行压缩路径，最慢 rank 的整步结果确有收益 |
| G | 固定训练配方的多 seed 和足够长训练 | 按项目正式精度目标及零增时目标验收 |

20–50步只作为启动/NaN/恢复检查，至少保留2000步连续压缩检查，再按实际模型延长到能判断质量的训练区间。2000步本身也不构成完整收敛保证。

<a id="acceptance"></a>

## 9. 精度、显存与耗时怎么验收

### 9.1 精度分三层记录

| 层次 | 必须比较 | 能说明什么 |
| --- | --- | --- |
| 算子 | 同一 q/rho/scale/update 的 B2-ref/fused：q、rho、重建 FP32、amax、版本 | 识别实现、舍入、尾部及队列错误；格式输出应与其参考一致 |
| 共享更新连续测试 | 同一外部 update、相同编码 scale 调度下，FP32 master 与压缩 master 的长期误差 | 隔离存储误差；不能证明闭环 loss 无损 |
| 整网闭环 | 各组对同 batch 用自身当前权重产生梯度，记录完整 loss/验证质量/grad norm/clip/异常 | 才能判断真实训练是否可接受 |

初始 raw 权重、q、scale/history、数据/RNG必须核对。任意 FP32 初值经过编码后未必逐位可重建，可增设 `init_only` FP32 对照来隔离一次初始微扰，但不能替换主 B1 基线。

建议诊断记录域ID、step、q差异比例、重建 master 的相对L2/最大绝对差、FP32 momentum/NS输入/输出差异、scale切换、rho端点比例、零码点及非有限数量。逐元素/逐阶段诊断单独跑，不放进正式吞吐采样窗口。

已有小模型在初始 master/q 一致的情况下仍出现后续分歧；不能用“模型小”推断整网自然没问题，也不能用最终 loss 更低宣布精度等价。原 T6 的“不可区分”也不是本流程的验收证据。整网质量阈值由训练任务确定；此前提到的千分之一来自别的 BF16 NS 场景，不自动成为 master 压缩已通过的结论。

### 9.2 显存按真实 storage 去重

若同一批覆盖元素在本 rank 都完整常驻，理想权重存储为：

| 方案 | 字节/参数，忽略少量统计元数据 |
| --- | ---: |
| FP32 master＋FP16/BF16 计算副本 | 6 |
| FP32 master＋一份 HiF8 q | 5 |
| q＋INT16，且 q 直接复用为计算权重 | 3 |
| q＋INT16，仍保留 FP16/BF16 计算副本 | 5 |

有分片时不能直接把全模型参数量乘表中数字。设本 rank covered owned 数为 `n`、已有计算 q buffer 总字节为 `Q`：B1约为 `4n+Q`，B2约为 `2n+Q+extra_owned_q`；如果不能共享 q，需要额外 owned q，则再加 `n`。其他 cache、padding、allocator 碎片和统计另外计账。

同时记录覆盖率、未覆盖原因、master/q/rho/gradient/momentum/activation/cache 分项、初始化峰值、稳态单步峰值、保存峰值以及 allocated/reserved。检查 `high_precision_val`、旧 flat buffer 和 optimizer 引用；只新增 q/rho 并不会释放 FP32。

### 9.3 整步计时边界

固定 batch、序列长度和梯度累积，记录最慢 rank 的完整 iteration 或一段稳定窗口的 tokens/s。必须包含：

- forward/backward/recompute、原梯度通信及 clip；
- momentum/NS、update路由、master commit；
- amax finalize、必要 scale 同步与版本发布；
- main→model 或替代发布路径、参数同步的暴露等待；
- 首次权重 layout/cache 重建及窗口结束的异步排空。

初始化、首次编译/warmup、checkpoint 导出单独报告；若 checkpoint 在训练窗口内周期执行，另报含其摊销的吞吐。不能把量化移到首次 forward 就从 optimizer 表里删掉它的整步成本。

微基准按238协议：同健康物理卡、同规格、每次完整被测调用前在同一 stream 读写完整256MiB驱逐，flush不计时，准备/恢复在flush前，保存flush/call计数与样本。整网吞吐保持正常cache/流水，不在每个内部kernel间插入flush；两类报告分开。

项目开发侧的数值参考、精度检查和单算子计时在238的950 NPU执行；Mac CPU、模拟器或其他服务器的结果不替代这份验收。实际训练环境A5的精度、构建和整网吞吐另外记录，不能用旧950PR结果代替。

运行前记录健康、型号、HBM、逻辑到物理卡映射及占用。238物理卡0禁止；卡1及Warning/Alarm状态按工作区约束允许，但实际超时/数值异常或其他任务干扰的样本作废重测，不终止他人任务。多rank对照使用同一设备集合及拓扑。

11B→8B的融合逻辑流量只是一项设计预算，不是加速比；正式对照应给 B1 同样的公共融合机会。**零增时以 B2-fused/B1 的整步时间比≤1.00为目标**，做交错、多轮稳定采样并报告波动/区间。区间无法区分增减时，写“尚不能判定”，不直接宣布零开销。

### 9.4 交回的结果表

| 指标 | B0 | B1 | B2-ref | B2-fused 串行 | B2-fused 流水 |
| --- | --- | --- | --- | --- | --- |
| 源码/配置/构建/设备集合 | 待填 | 待填 | 待填 | 待填 | 待填 |
| 覆盖参数与真实存储字节 | 待填 | 待填 | 待填 | 待填 | 待填 |
| train loss完整曲线及验证质量 | 待填 | 待填 | 待填 | 待填 | 待填 |
| 最大/平均loss差异、FP32重复噪声 | 待填 | 待填 | 待填 | 待填 | 待填 |
| 非有限/skip次数、clip统计 | 待填 | 待填 | 待填 | 待填 | 待填 |
| checkpoint恢复后连续结果 | 待填 | 待填 | 待填 | 待填 | 待填 |
| 稳态/单步峰值allocated与reserved | 待填 | 待填 | 待填 | 待填 | 待填 |
| master更新＋发布、scale与通信暴露等待 | 待填 | 待填 | 仅诊断 | 待填 | 待填 |
| 最慢rank整步ms / tokens/s / 采样波动 | 待填 | 待填 | 不作融合验收 | 待填 | 待填 |
| 相对B1整步时间比 | 参照 | 1.00 | 不作融合验收 | 待填 | 待填 |

精度不通过的候选可以保留工程诊断数据，但不能标记为省显存方案已验收。

## 10. 同事接手时需要带走什么

### 10.1 文件和实现任务

最小交接材料包含：本文、[逐函数适配设计](../origin_code/MASTER_WEIGHT_INTEGRATION_CN.md)、原始 `origin_code` 三文件、[算法说明](../IMPLEMENTATION_CN.md)、master 参考/Kernel B/调用原型，以及 [最小模型及证据说明](../examples/master_weight_minimal/README_CN.md)。

master 原型原来在同级 `moun_companding`，这次上传已将三份必要源码逐字节复制到 [reference_sources/master_weight](../reference_sources/master_weight/README.md)，并记录原路径和 SHA256。克隆本实验分支即可查看，不再依赖仓库外链接；它们仍是参考源码，不由现有 drop-in 安装入口构建。旧源码压缩包不会自动包含后来新增文档、`origin_code`、根算法文档、`examples` 和这些参考副本；现有 release 脚本也未覆盖全部这些目录。请克隆当前分支，不要只转交旧 tar.gz。

实施分工可按三条工作线拆开：

| 工作线 | 产出 |
| --- | --- |
| 算子 | A5 master 编译/队列、尾部与多域、统计归约、同格式精度报告、ABI/source manifest |
| 框架 | registry、真实 low-precision q绑定、梯度/clip、owner buffer、checkpoint与失败/skip语义 |
| 训练验证 | B0/B1/B2对照脚本、相同输入证据、长程loss、显存分解、最慢rank整步及流水trace |

第一轮先交回覆盖报告、B1 publisher 接入前后对照、B2-ref 的首次分歧和 checkpoint 回放；再交 B2-fused 与参考的算子对齐；最后交整网串行/流水结果。这样每个阶段都能知道问题来自算法、框架还是 kernel。

### 10.2 原始参照文件指纹

本交接文档写入时原文件保持不变：

| 文件 | SHA256 |
| --- | --- |
| `origin_code/optimizer.py` | `48dec14c94b5b51fd001cef6a48a0fa8fd33adc288dcb3d1148256cfba121664` |
| `origin_code/muon.py` | `2c32dd514bc8e5a8f0133bfd0b7a7bdde1af7cdf1fd44493495fcc6f9eb75881` |
| `origin_code/launch_pangu_hif8_dts_tp2ep2.sh` | `af27794947cca9a7e9a7a1b2de2ddb53c336de00e95a0025fde2474d36ae0f2a` |

实施时从独立分支/实验脚本开始，记录修改后的源码和配置指纹。本文是接入与验收安排；本次上传包含文档、原始参照、参考算子和已有诊断材料，没有执行新NPU实验、没有改训练源码，也没有发布新的可运行 master 安装包。

