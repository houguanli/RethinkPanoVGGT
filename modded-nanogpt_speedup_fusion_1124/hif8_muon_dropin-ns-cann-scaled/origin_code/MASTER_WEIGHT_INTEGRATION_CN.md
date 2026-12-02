# PanGu 整网接入 HiF8＋INT16 master：算子与源码改造方案

日期：2026-11-09。状态：**实现设计与拟改代码，不是已启用的训练功能或性能验收报告**。

本文围绕同目录的 `optimizer.py`、`muon.py` 和启动脚本，落实 master-only 接入。
原始三个文件保留作对照；本文中的新模块、接口、配置及代码片段都明确属于待实现内容。

给实施同事的执行入口见 [整网接入与验证交接](../docs/MASTER_WEIGHT_FULL_NETWORK_HANDOFF_CN.md)（2026-11-11）：按加载、单步、分桶重叠和验收顺序组织；本文保留逐函数与算子契约的详细说明。

快速定位：[scale提前准备](#scale-schedule)、[算子契约](#operator-contract)、[optimizer.py修改](#optimizer-patches)、[muon.py修改](#muon-patches)、[加载与保存](#weight-loading)、[前反向修改](#forward-backward)、[启动配置](#launch-config)、[实施与验收](#implementation-checks)。

可执行的加载/训练示例见 [最小模型与离线转换说明](../examples/master_weight_minimal/README_CN.md)。它演示“原始权重启动时转换”和“加载预转换的压缩 checkpoint”两种等价初始化，以及中途续训。单独离线转换是可选项；每步 master 更新后的 split 仍然需要做。该示例使用 q-only 权重精度的普通 matmul 和 Python 参考更新，不代表本文的整网融合算子已实现。

补充实测见 [输入一致性与INT16补偿定位](../examples/master_weight_minimal/INT16_DIAGNOSIS_CN.md)：在10122环境同卡完成了参考NS及真实CANN scale-add NS对照。输入/重复FP32检查通过，补偿有效，但微小master误差跨越HiF8舍入边界后会进入梯度/NS反馈；闭环训练尚不能宣布精度无损，不能仅以master往返误差小作为验收结论。

## 1. 本轮边界与现有代码事实

目标是：**原 momentum/NS 不变，只把被覆盖层的 FP32 master 换成 HiF8 q＋INT16 rho；前反向继续消费 HiF8 q，最终完整 iteration 不增加时间。**

首版以普通 `Muon` 为主，保留原 NS、NS 输入/更新方向通信、梯度累积、unscale、全局 clip、学习率与 weight decay 语义。`FsdpMuon`、独立 vendor AdamW 和其他外层分布式优化器不能凭接口相似自动启用；需要分别完成 owner/分片接入。未覆盖参数保持原 master/优化器实现。

已确认的源码事实：

| 位置 | 现状 | 对接入的影响 |
| --- | --- | --- |
| [optimizer.py](optimizer.py#L860)，`Float16OptimizerWithFloat16Params.__init__` | 创建 FP32 master，替换 `param_groups`，设置 `model_param.main_param` | 必须改变覆盖层的 master 所有权；仅增加 q/rho 不省掉原 FP32 |
| [optimizer.py](optimizer.py#L762)，`step_with_ready_grads` | 内层更新后统一 copy main→model | 覆盖层要跳过重复 copy/量化，改用融合算子发布的 q |
| [muon.py](muon.py#L977)，`_apply_newtonschulz_update_per_buffer` | 对已经返回本地 shard 的 update 做 FP32 decay/add | 普通 Muon 的 master 融合落点在这里 |
| [muon.py](muon.py#L198)，`use_fused_muon` | 通过 PanGu `get_scaled_add_matmul` 选择 NS | 本轮保持它；这里的 NS 不由包内 `ns.backend` 决定 |
| [optimizer.py](optimizer.py#L1821)，`ChainedOptimizer.step` | 先准备全部梯度、算全局 norm，再裁剪并更新 | 保留整个屏障；不能提前拿未裁剪梯度更新权重 |
| [optimizer.py](optimizer.py#L1762)，`ChainedOptimizer.step_with_ready_grads` | 配置允许时，第一个子优化器完成后启动参数同步 | 复用现有通信窗口，不能默认脚本已开启该配置 |

启动脚本实际指定 4 进程、TP=2、EP=2、EP-inner=4、`hif8-dts`、history=16、interval=10、`fp8-param-gather` 和 `save-bf16-model`。这不足以推断真实 optimizer wrapper、dense/expert 的参数同步组或存储分片。**EP 与 DP 的关系不能简单按 `4/(TP*EP)` 推算。**

当前 `origin_code` 只有两个 Python 文件和一个 bash。低精度 tensor、DTS quantizer、分布式 optimizer/buffer 和构建工厂尚未提供。后文给出这些位置必须满足的适配契约，但不把拟新增函数写成现有 PanGu API。

完整依赖是：

```text
本轮所有 microbatch 的 forward/backward/recompute 读取旧 q_t
    → 梯度通信、unscale/非有限检查、全局 clip
    → 原 momentum + 原 NS + update 路由
    → 本地 master 融合提交：merge → decay/add → split
    → 发布 q_(t+1) / 当前解码 scale / ready event
    → 原参数同步、下轮 forward

提交期间收集 amax_(t+1) → 更新权重 DTS 历史 → 准备未来编码 scale
rho_(t+1) 留在 master owner，不放进普通前向参数 gather
```

不能通过首个 forward 临时 merge/重新量化把成本移出 optimizer 计时；它仍属于完整 iteration 的成本。

## 2. 算法、状态所有权与 scale 的含义

算法依据：[IMPLEMENTATION_CN.md](../IMPLEMENTATION_CN.md)。首版格式 v1 保持其定义，不静默改变零码点行为；该边界及 v2 提案见附录 A。

对一个**逻辑量化域**保存：

```text
q      : 原生 HiF8 字节，1B/元素；是模型实际消费的计算权重
rho    : INT16，2B/owned 元素；只用于优化器重建
s      : FP32、有限正的2的幂；编码乘数
version: 本组 q/rho/s 的逻辑版本
```

非零码点的重建为：

```text
h = gap_up(abs(q))/2  if rho >= 0 else gap_dn(abs(q))/2
w = sign(q) * (abs(q) + rho/32768 * h) / s     # FP32
```

前向只使用 `q/s`，不使用 `rho`。如果 GEMM 元数据叫 `scale_inv`，这里应绑定 `1/s`，**不是 s**。它也不是 momentum 的 per-group 反量化 scale。

`rho` 每步重新编码，但**上一步 rho 必须参与本步 merge**。不能把“不独立累加残差”理解为每步先清零 rho。

必须保留：q 的最近舍入、同距远离零；rho 的 nearest-even 和 `[-32768,32767]` 截断；双侧不对称 gap；分母 32768；scale 为 2 的幂；master 更新全程 FP32。主权重没有 momentum companding 的 gamma。

“一个逻辑量化域”以现有权重 quantizer 的实际消费范围为准：

- 可以是一个 TP-local Linear 权重；也可以是 packed MoE 参数内的一个专家。
- `(48,512,2560)` 不自动代表一个 scale，也不自动代表48个 scale；取决于原 grouped GEMM 的权重量化粒度。
- 不把 master 切成 momentum 的 group128 来定标。128对齐只是旧 kernel 的覆盖条件，不是本算法的 scale 粒度。
- 一个逻辑域如跨 optimizer shards 分布，应使用能重建该计算权重的同步组统一 scale；不同专家或独立 TP GEMM 不应因为在同一进程而共用 amax。

需要区分两份 q 的角色：`q_owned` 是优化器下一步必须能读到的 owned master 主项；`q_compute` 是模型/GEMM 可访问的完整计算权重。单卡可共享同一存储，分片下可能是同一 full-q buffer 的 view，也可能需要独立 owned shard。**如果参数/梯度 buffer 被复用而会覆盖旧 q，就不能把这个临时 buffer 当 persistent master。**

仅标记 `MXFP8Tensor` 类型不够；要核对真实 HiF8 格式、scale 粒度、rounding、layout、owner slice 和所有消费者。首版只覆盖本来就以 HiF8 计算的支持矩阵；norm/bias 保留原 master。一个 tied 参数只要仍有不支持的消费者，首版就不压缩，不能只按其中一个 Linear 的使用方式判断。

<a id="scale-schedule"></a>

## 3. 如何提前得到 scale：初始化与逐步状态机

### 3.1 “提前量化”先分清目的

**scale 只需要 amax，不需要先把整张权重完整量化一遍。** 初始化确实要生成一次 q/rho；常规训练则应复用融合更新输出的 amax 来准备未来 scale。

统计来源是未量化的高精度值；不能为了调用只接收BF16的量化接口，先把FP32 master降精度来“拿一个scale”。原生dynamic-quant返回的scale方向/粒度也不自动等于本文的编码乘数s。

初始化顺序：

```text
未量化的 BF16/FP32 初始化值或 checkpoint master
    → NPU 分块 absmax
    → 必要的按量化域 AllReduce(MAX)
    → s0 = 2^floor(log2(15 / amax0))；全零域取1
    → split_init(raw_weight, s0) 得到 q0/rho0
    → 模型绑定 q0、1/s0、version0
    → 确认初始化读取完成后释放覆盖层的高精度临时值
```

不要先只生成 HiF8 q，丢掉原值后再设置 rho=0。FP32 master 基线与压缩版必须从同一个未量化初值出发。

### 3.2 推荐的单遍 delayed-scaling 时序

定义 `C_t=(q_t,rho_t,s_t,v_t)` 表示更新前状态；`a_t` 是生成该状态时收集的、**编码前 FP32 权重**的 amax。初始化提供 `a_0`。

| 阶段 | 做什么 | 用哪个 scale |
| --- | --- | --- |
| 本轮开始前 | 从已知的 `a_0...a_t` 历史准备本轮编码 scale `e_t` | 旧状态仍解释为 `s_t` |
| master 提交 | 用 `s_t` 重建旧 master；原 FP32 算式得到 `w_(t+1)` | 解码 `s_t`，编码 `e_t` |
| 提交输出 | 写 `q_(t+1),rho_(t+1)`，收集 `a_(t+1)` | 新状态的当前 scale 是 `s_(t+1)=e_t` |
| 后续阶段 | 归约 `a_(t+1)`、更新16项权重历史，按10步策略准备 `e_(t+1)` | `e_(t+1)` 仅供未来提交，不绑定当前 q |

这不是预测未知的新权重；是用已经产生的权重统计选择下一次编码网格。准备动作不必在每个 master 调用前同步等待：统计、scale 更新可以同后续 bucket 的 NS/原参数同步排程，但下一次编码使用它前必须等事件。

例如旧状态用64编码，本轮已准备128：必须先以64解码，再以128写新 q/rho，并向 forward 发布 `1/128`。即使后台已算出未来256，也不能把 `1/256` 配给这份 q。

概念接口如下；它们是**拟新增接口**，不是当前可调用代码：

```python
decode_scale = state.current_scale
encode_scale, scale_ready = weight_dts.scale_for_commit(domain_id, successful_step)
compute_stream.wait_event(scale_ready)
result = master_ops.commit_muon(
    state.q_owned, state.rho, decode_scale, encode_scale,
    local_update, decay=1.0 - lr * weight_decay, alpha=-adjusted_lr,
)
state.publish(result.q, result.rho, encode_scale, result.ready_event)
weight_dts.consume_amax_for_future(domain_id, result.amax_partials, result.ready_event)
```

必须为 `current_scale`、`encode_scale`、未来 scale 分配独立版本/slot，不能原地先覆盖旧 scale。DTS 与 master 共用同一权重 scale 管理器，不能让 forward 另行改 scale。已有 activation/gradient DTS 保持原逻辑。

### 3.3 与现有 hif8-dts 对齐的门槛

脚本指定 history=16、interval=10，但仅凭这些参数，不能确认现有权重 scale 是否为2的幂、是否 nearest、是否含本轮 amax。接入前记录实际规则：

1. 若它已满足上述单遍 delayed 语义，复用原历史、step counter 与 collectives。
2. 若它要求用本轮更新后的精确全局 amax 立即编码本轮权重，严格单遍做不到；需第二遍读取/重算，或 FP32 临时缓存，成本必须计时。
3. 若它用非幂 scale 或 hybrid rounding，修改属于**权重前向策略变化**。先让 FP32 master 对照组采用相同新策略，再单独切压缩 master，不能把两项改动混在一个 A/B 中。

第一版保留16/10作为实验配置，不擅自改为128/512。“任意 delayed 间隔安全”是文档中特定仿真结果，不是对任意整网轨迹的溢出保证。

### 3.4 跨 rank 的 amax

每 tile 输出更新后 FP32 权重的 absmax，先按逻辑域分段归约。将同一同步组内各逻辑域 amax 按稳定 ID 顺序打包成 FP32 向量，执行 `AllReduce(MAX)`；不是 AllGather 权重，也不是全网一个 amax。无跨 shard 共享 scale 的域不凭空增加 collective。

通信组来自真实 parameter-gather / quantizer 拓扑。norm 的全局梯度裁剪组不能直接替代权重 amax 组；不能把不同专家归约成同一个 scale。空 shard、padding、不持有域的 rank 需有确定的中性值与一致的 collective 顺序。

只有成功更新才推进 master/DTS step；skip step 不更新 q/rho、不推进版本或历史。当前版本的 q 通信不等待其本轮统计产生的“未来 scale”，但**一定要携带当前实际编码 scale**。

<a id="operator-contract"></a>

## 4. 融合算子如何写

### 4.1 复用已有核心与新增算子清单

已有 [Kernel B](../reference_sources/master_weight/easyasc_kernels/master_weight.py#L140) 可复用算法与 tile 组织：重建、FP32 decay/add、q/rho 编码、tile amax 已经融合。当前源码固定导入 `easyasc.a5pr`，update 为 BF16，旧有效范围依赖对齐；不是当前 A5/9.2/2.12 的已验收实现。

| 拟新增接口 | 用途 | 热路径要求 |
| --- | --- | --- |
| `hif8_master_split_init` | 原始权重→真实1B q、2B rho | 只初始化/迁移调用 |
| `hif8_master_muon_commit` | q/rho重建＋原Muon权重更新＋新q/rho＋amax | 一次 fused Vector launch，不输出整张FP32 master |
| `hif8_master_finalize_amax` | tile统计→每域amax | 处理小统计数组，不重读完整权重 |
| `hif8_master_merge_export` | checkpoint BF16导出、调试 | 非常规每步前向操作 |
| `fp32_master_muon_commit_and_q` | 同样融合的FP32更新＋q刷新对照 | 基线优先核验已有原生/编译实现；没有等价接口才补控制kernel |

这些不是 `torch_npu` 已有算子名。现有 CANN NS/矩阵算子继续使用，不重写 Cube NS。若需要覆盖 AdamW 矩阵，另加保留其原 m/v dtype、bias correction、eps 和更新精度的分支；不能把 FP32 `g_corr` 强制变成 BF16 来调用 Muon commit。

### 4.2 第一阶段 ABI

单量化域的逻辑契约：

```text
输入：
  q_old       UINT8[N]       原生HiF8 carrier，不是线性INT8
  rho_old     INT16[N]
  s_decode    FP32[1]        正、有限、2的幂
  s_encode    FP32[1]        提前准备的本轮编码乘数
  update      BF16[N]        原NS已返回的本地owned更新分片
  decay       FP32 scalar   1 - lr*weight_decay
  alpha       FP32 scalar   -adjusted_lr

输出：
  q_new       UINT8[N]       可在生命周期满足时与q_old同地址
  rho_new     INT16[N]       可与rho_old同地址
  partials    FP32[T,8]      每tile一个32B统计slot，lane0为amax
  status      INT32[...]     数值/格式诊断标志；接入现有异常处理

元数据：N、owned offset、逻辑域ID、源/目标layout、格式版本
不输出：完整FP32 master、完整FP32 residual、第二份长期BF16模型权重
```

旧原型统计槽只有 lane0 有定义，归约使用 `partials[:,0]`，不能对所有8列取max。新实现如扩展其他lane语义，必须初始化并登记格式。

整网版本支持多量化域 worklist：每个 descriptor 保存 q/rho/update 地址、长度、域ID、scale索引、优化器组和合法写入范围。静态形状/offset在初始化时准备，LR变化时更新标量。不能因48专家就发48次很小的 Python调用；可合并成一次多域 kernel，但各域 amax/scale 仍独立。

### 4.3 tile 内计算

以下是计算顺序伪代码，临时 `w` 不对应完整 HBM tensor：

```python
# 每个tile / 每个合法lane
q_fp32 = decode_native_hif8(q_old)                 # 直接FP32，禁止先BF16
w = merge_using_asymmetric_gap(q_fp32, rho_old, s_decode)
w = fp32_mul(w, decay)                            # 保留原mul的舍入
w = fp32_axpy(w, widen_bf16(update), alpha)         # 匹配原add(alpha)的舍入
partial_amax = reduce_max(abs(w))                  # 编码前、未缩放的FP32值
z = fp32_mul(w, s_encode)
q_new = cast_hif8_nearest_ties_away(z)             # 禁止HYBRID
rho_new = encode_int16_using_new_q(z, q_new)        # gap选边、N=32768、clamp
store(q_new, rho_new, partial_amax)
```

编译器不得把 decay 与 add 随意重关联，或省掉必须保留的 FP32/BF16舍入。权重重建后不转BF16，更新值本身是原NS已经产生的BF16结果。

q/间隙取值有限，可使用原生HiF8转换＋精确位操作，或小型码点表。gap、32768以及合法scale均为2的幂；在已验证的正常范围内，可用精确指数缩放/倒数乘法替代一般除法。不得用近似 `log2/exp2` 实现格式规则，也不复用 momentum 的 ln/exp 逆幂。

### 4.4 搬运、尾部与提交流

- q/rho双缓冲必须等待 MTE3 读完 UB slot 后再由 MTE2 复用；保留旧原型的显式 slot 依赖。
- 每个 owned 元素只由一个tile写入；old/new scale在整个kernel期间不可被覆盖。
- 旧原型按 `count//64` 处理，不能作为任意长度尾部的实现。正式版本必须 mask 尾部，或使用显式padding且不改变原 tensor 的有效shape、统计和checkpoint范围。
- A5需按真实target facade、mask dtype、CANN/torch_npu ABI重新构建。不能把旧A5PR `.so` 搬到A5使用。
- 接入TorchNPU原生队列并正确 `record_stream`，使本算子与已有CANN NS、copy及HCCL顺序一致；新master绑定需扩展既有队列桥接，不能假设旧白名单已支持它。
- 返回设备 ready event；通信stream等该事件。普通每步提交不增加 `torch.npu.synchronize()`、逐参数 `.item()` 或全局barrier。
- 非有限值/溢出处理必须与训练异常策略接上并计时。原地提交失败后不能假装仍有可重试的旧q/rho；需要终止/恢复有效checkpoint，或另行实现并计账的事务备份。不能只调大scale继续使用已损坏状态。
- status及统计的有效lane每次都要写全，不能残留上一轮标志；未定义lane不参与归约。状态检查如引入同步/collective，其开销也必须进入对应模式的计时。

## 5. 新增模块与框架适配接口

建议在实施阶段新增以下模块；**当前文件树中并没有这些新实现**：

```text
hif8_muon_dropin/master_weight/
    state.py          # MasterEntry、QuantDomain、VersionToken、dtype/格式校验
    ops.py            # 编译库加载、Tensor校验、原生队列提交
    engine.py         # FP32对照/压缩提交、scale时序、覆盖报告
    pangu_adapter.py  # 绑定真实QuantizedTensor/DTS/buffer/owner，不猜字段
    checkpoint.py     # q/rho/scale及原momentum状态的保存/恢复
hif8_muon_dropin/kernels/master_weight.py
```

原来三份 `origin_code` 文件不是安装补丁的自动覆盖对象。实现时根据本文逐函数合并，保留原回滚文件；不能用旧的单文件安装器覆盖这份不同版本的 `muon.py`。

### 5.1 数据结构

以下是待实现的数据结构说明，不是可直接粘贴运行的 dataclass：

```text
MasterEntry
  model_param               原模型Parameter/QuantizedTensor
  optimizer_param           放进torch optimizer参数组的Tensor
  storage                   fp32 或 hif8_int16
  fqn / split_fqn            稳定参数/专家身份；不能只用本次Python id
  logical_shape / owner_slice / grad_slice / optimizer_group
  model-to-optimizer attributes（shared、TP属性、ns_shape等）
  q_owned / rho_owned        只在压缩master存在
  domains[]                 每个实际权重量化域对应一个QuantDomain
  current_version / ready_token

QuantDomain
  domain_id / offsets / valid_length / layout
  compute_q_binding         参数gather/模型实际消费的q存储
  current_scale / inverse_scale
  prepared_encode_scale / scale_ready_event
  amax_history / interval_counter / sync_group
  transpose_cache_binding / cache_version
```

梯度不属于 master storage。其 FP32 backing 继续来自原梯度buffer/`main_grad`，不会因为 master dtype 改变而转 BF16。

### 5.2 adapter 必须回答的问题

为每个候选权重建立以下**拟新增**协议：

```text
inspect_weight(model_param) -> 是否真的原生HiF8、quantizer、所有消费者
describe_domains(model_param) -> scale粒度、layout、域ID、每域有效范围
describe_owner(model_param) -> 本rank owned范围、TP/DP/EP映射及同步组
get_initial_high_precision_source(model_param) -> 原始未量化值/加载流
get_fp32_optimizer_grad(entry) -> 当前宏步的原FP32梯度/本地分片
bind_published_q(domain, q, inverse_scale, version, ready_event)
invalidate_or_refresh_weight_transpose(domain, version)
wait_old_weight_readers(domain) -> 原版本读取/通信的完成依赖
export_or_reshard_master(entry, destination)
```

需要实际低精度 tensor/quantizer 源码才能实现这些函数。不能写成 `model_param._q = ...`、`quantizer.scale = ...` 后假定前向就会使用它，因为真实字段名、layout和缓存规则尚不清楚。

覆盖检查首先限定原生HiF8、支持的量化粒度、所有消费者兼容、owner映射明确、更新后q可发布。首版如只实现Muon commit，非Muon权重明确保留FP32并报告原因；不能降低其更新精度来凑覆盖率。报告列出 eligible/covered/skipped、owned参数量、实际storage alias以及每个域的scale规则。

<a id="optimizer-patches"></a>

## 6. optimizer.py 的逐函数改造

### 6.1 创建 master：不能保留一个完整FP32“占位参数”

改 `Float16OptimizerWithFloat16Params.__init__`（约860行）：

- 未覆盖参数保留现有 FP32 master 构建。
- 覆盖参数、FP32对照模式：仍创建原FP32 master，但由共同 q publisher 管理权重 scale/q。
- 覆盖参数、压缩模式：**不创建 FP32 master**；保留原模型Tensor作为 optimizer 参数身份，压缩数据保存在 registry，FP32梯度用 decoupled grad 传递。
- 不把 `(q,rho,s)` 塞进旧 `main_param` 字段冒充Tensor，也不保留一个同尺寸FP32 Parameter只用于索引。

以下是拟改的关键分支，`master_registry` 是新对象：

```python
if master_registry.eligible(model_param, param_group):
    if master_registry.storage == "hif8_int16":
        optimizer_param = model_param
        entry = master_registry.create_compressed_entry(
            model_param=model_param,
            optimizer_param=optimizer_param,
            initial_source=adapter.get_initial_high_precision_source(model_param),
        )
    else:
        optimizer_param = create_fp32_master_as_before(model_param)
        entry = master_registry.create_fp32_reference_entry(model_param, optimizer_param)
else:
    optimizer_param = create_master_as_before(model_param)
    entry = make_legacy_entry(model_param, optimizer_param)
param_group["params"][index] = optimizer_param
entries.append(entry)
```

片段中的 `create_*` / `make_legacy_entry` 是对原代码段的命名，不是现有函数。实现时必须保留原属性复制和已有状态迁移，尤其 `shared`、TP属性、`ns_shape`、`model_name`、`not_allgather`。

原 `float16_groups` 与 `fp32_from_float16_groups` 依赖相同长度的 `zip`。压缩后不能简单删一个列表的元素而继续原zip。新增统一 `entries` 显式配对；旧FP32列表只服务未压缩项及兼容保存，覆盖模型项另有明确索引和zero-grad路径。

若实际选择的是未提供的 `DistributedOptimizer`，需要在它创建FP32 master shard/flat buffer的位置做同样改造，而不只是改本构造器。旧FP32大buffer只要还有view被引用就不会释放；应分开组织覆盖/未覆盖存储，审计所有引用再释放。

### 6.2 梯度映射：统一使用现有 decoupled-grad 通路

原 `param.grad` 受参数逻辑shape/dtype约束。不能把FP32梯度强塞给逻辑BF16/FP8参数的 `.grad`，更不能因此把梯度降精度。

建议对启用新master整合的**整个子优化器**设置“使用decoupled梯度”属性；覆盖和未覆盖参数都赋予相应 FP32 `decoupled_grad`。这不必改变原梯度buffer的物理存储。

改动点：

| 方法 | 改动 |
| --- | --- |
| `_copy_model_grads_to_main_grads`，约1045行 | 按entries取原 `main_grad`/`.grad`和本地owner映射；绑定到optimizer参数的`decoupled_grad`；未压缩项按需要保留原`.grad`兼容 |
| `_collect_main_grad_data_for_unscaling`，约1006行 | 收集相同decoupled梯度，不再只遍历FP32 master列表 |
| `get_main_grads_for_grad_norm`，约167行 | 使用统一的`uses_decoupled_grads`判定；shared/TP duplicate过滤完全保留 |
| `clip_grad_norm`，约233行 | 给原clip helper传同样的decoupled判定，不改变clip公式 |
| `ChainedOptimizer.step`，约1821行 | 仍先汇总全局norm，再给每个child按其判定裁剪；不能每个专家/child单独算clip系数 |
| `zero_grad`，约990行 | 包括压缩项的模型grad/decoupled字段，保留原梯度buffer清理的责任和时序 |

判定伪代码：

```python
uses_decoupled_grads = (
    config.use_precision_aware_optimizer_no_fp8_or_ds_fp8
    or master_registry.integration_active
)
```

不要只给压缩项设置 `decoupled_grad`，再对整个child启用该判定；那会漏掉未覆盖参数。每步重新取得真实grad view，不能把上一步可能已被重分配的 `main_grad` 地址永久缓存。

需要核对原 `clip_grads.py` 对decoupled属性的约定；不在此重写 norm、epsilon、NaN 或系数计算。所有改动都以“相同原始梯度得到相同clip后FP32梯度”为验收。

### 6.3 模型回写：覆盖项只发布，不重复量化

改 `_get_model_and_main_params_data_float16`（1026行）和 `_copy_main_params_to_model_params`（1065行）：

```python
legacy_model, legacy_main = collect_only_legacy_copy_pairs(entries)
_multi_tensor_copy_this_to_that(legacy_main, legacy_model, overflow_buf)
master_registry.publish_completed_weight_versions()  # 绑定地址、scale和event；不merge
```

压缩项的新q已经由commit产生；这里不能再 `merge -> model.copy_ -> 自动量化`。FP32匹配对照同样由共同publisher提供q，避免两组前向策略不同。

旧代码为MXFP8 checkpoint设置 `model_param.high_precision_val = main_param.data`。覆盖项不得继续保留完整FP32引用，应改为checkpoint导出时通过registry分块重建。初始化用 `_high_precision_init_val` 也要在安全时释放；不能仅删除 optimizer 列表却保留这些引用。

### 6.4 正常提交、skip与原参数同步

在 `step_with_ready_grads` 中，registry只在原unscale/clip/anomaly检查通过后开始一次提交；内层返回后完成版本登记，并沿用原模型同步入口。无更新的域不伪造新q版本，skip step不重新编码旧状态。

`ChainedOptimizer.step_with_ready_grads` 原有 `start_param_sync(force_dispatch=True)` 接点保留。新q必须在其对应事件之前写完；不能因为Python函数已返回就认为设备数据完成。更细的按bucket提前gather是第二阶段，先不重排全局collective顺序。

### 6.5 保存、加载与高可用

约1251行的 `state_dict/load_state_dict`、1302行的DCP方法，以及1194行起的恢复/传输接口都要认识压缩master：

- 旧 `fp32_from_fp16_params` 仅保存未压缩项或B1的FP32 master；覆盖项新增按FQN/分片记录的 `hif8_master_state`。
- 不能继续用“当前第i个参数”对齐旧checkpoint列表；参数身份改变后应按模型名、split FQN与owner范围映射。
- PyTorch可能按optimizer参数逻辑dtype转换状态。新覆盖参数可能逻辑为BF16，必须保护原FP32 momentum及Adam状态的dtype，不能只保护新rho。现有 `OptimizerStateMixin` 只保护旧momentum的q/scale，尚不足够。
- `init_state_fn` 不能因为新的optimizer参数逻辑dtype是BF16就按 `zeros_like(parameter)` 建立低精度状态；按原优化器状态策略创建，并在恢复时核对实际dtype。
- `rho`恢复为INT16，q恢复为原生byte载体，scale/history保持FP32；原momentum、step计数及其他状态保持保存时的dtype/布局。
- DCP/恢复应同步q、rho、当前scale、版本、DTS历史和原优化器状态，不能把rho当FP32参数的一个view。
- TFT/owner-state迭代器需要返回实际compact状态；不允许仍传输已不存在的FP32 master，或只恢复q而漏掉rho。

异步checkpoint必须冻结同一版本：等待提交/相关通信，或复制一份一致的压缩快照后再异步写。普通 `state_dict()` 返回的live view并不自动是事务快照。

还要审计诊断/shape报告中直接读取 `p.grad`、`p.dtype`、`p.data` 的地方。它们应通过新gradient/master接口取值：逻辑BF16的模型参数不代表momentum也降成BF16，`.grad is None`也不代表decoupled梯度不存在。DCP的状态shape与分片依据实际owner/状态元数据，不能仅从模型参数的完整shape推导。

<a id="muon-patches"></a>

## 7. muon.py 的逐函数改造

### 7.1 绑定registry并取得正确梯度

给普通 `Muon` 新增可选registry绑定，默认 `None` 保持原行为；由实际optimizer wrapper在entries创建完成后绑定。若factory不经过已适配wrapper，需要显式报错，不能带着缺失的FP32 master进入原更新分支。

新增统一梯度读取helper，替换普通Muon中momentum及AdamW分支的 `.grad` 读取：

```python
def optimizer_grad(parameter):
    if getattr(parameter, "_optimizer_uses_decoupled_grad", False):
        gradient = getattr(parameter, "decoupled_grad", None)
    else:
        gradient = parameter.grad
    if gradient is None:
        raise ValueError("Optimizer gradient is missing")
    return gradient
```

标记由新wrapper给该child的所有optimizer参数设置。shared/TP属性和dist_metas必须跟随新的optimizer参数身份重建，不能继续以已被移除的FP32 Parameter作为dict key。

`_update_muon_momentum`（329行）的数学完全不变：取原FP32梯度、原状态dtype和原beta，产生同样BF16 NS输入。新master不调用 momentum 的HiF8 encode/decode；`--use-fused-muon` 仍控制原CANN NS。

### 7.2 master提交插在本地update已到达之后

在 `_apply_newtonschulz_update_per_buffer` 中保留TP gather、reshape、NS、TP/DP slice。替换约977行的末端：

```python
if self._master_registry is not None and self._master_registry.owns_weight_update(p):
    self._master_registry.commit_muon(
        optimizer_param=p,
        local_update=update,
        decay=1.0 - lr * weight_decay,
        alpha=-adjusted_lr,
    )
else:
    p.data.mul_(1 - lr * weight_decay)
    p.data.add_(update, alpha=-adjusted_lr)
```

registry对B1调用FP32 master＋q刷新对照，对B2调用q/rho commit；两者输出都由同一个q publisher绑定模型。压缩项漏接时应在初始化校验中失败，不能静默落回 `p.data.mul_()`。

`adjusted_lr` 仍由完整NS矩阵shape计算，不能按本地shard、expert微批大小重算。原NS最终update的BF16舍入保留；首版不把master直接接到最后一次matmul的FP32累加器来绕过该舍入。

### 7.3 AdamW与FsdpMuon的范围

普通Muon的 `_update_adamw_params`（983行）要使用同一个gradient resolver。首版未支持的AdamW权重保留真实FP32 master并从覆盖报告中扣除；若将来覆盖，则在原bias correction之后接FP32-update版本或完整融合AdamW commit，保留原m/v存储精度和eps。

`FsdpMuon` 的多个更新入口、replicate-owner与广播路径不能只替换一个 `mul_/add_` 就算接完。第一版应拒绝在未适配的FsdpMuon上启用压缩master；后续按其owner映射、update回传和恢复接口单独接入。不能因源码里同时有这个class就推断当前启动使用它。

<a id="weight-loading"></a>

## 8. 加载、初始化、恢复与导出权重

### 8.1 新模型／model-only checkpoint

第一阶段需要让覆盖检测、权重loader与quantizer共同建立量化域。具体顺序：

1. 按原模型配置创建参数/分布式元数据，确定覆盖名单与每个域的owner。
2. 保留原始未量化权重源。已有 `_high_precision_init_val` 可作为来源，但需按真实DTensor/owner slice取值；不能先把它丢掉，再从q反推master初值。
3. 按3.1校准s0，生成同一个初值的 q0/rho0；FP32对照保留相同原始master，并按相同s0生成相同计算q。
4. adapter把q0、inverse scale、版本与必要layout绑定到现有低精度参数/参数buffer。覆盖参数不走完整FP32 master clone。
5. 在初始化算子和buffer绑定完成后释放不再需要的高精度初始化引用；建立原优化器状态和grad映射。
6. 原参数同步完成后才开始第一轮forward。

如果模型创建过程已经产生旧策略的q，允许在首次forward前从保留的高精度源重新建立匹配的q/rho；B1和B2都采用这一初始化策略。不能只让候选换初值。

`save-bf16-model` 提供的model-only权重可用于新训练初始化，但它不携带完整rho信息，不能冒充一次精确的压缩优化器恢复。

### 8.2 从已有 FP32 master checkpoint 迁移

有完整optimizer checkpoint时优先读取其 FP32 master，不用模型BF16副本替代更精细的master：

```text
checkpoint参数身份/分片信息
    → 读取对应FP32 master块
    → 校准整个逻辑量化域的amax/s0
    → 用该域同一s0编码每个owned块
    → 恢复原momentum/其他优化器状态与step
    → 共同publisher刷新前向q及metadata
```

逐块加载时，不能每读一个小块就用它自己的amax定标。需要先完成域amax校准，再对同一权重源编码；可以两遍读取checkpoint/分块搬运，或暂存单个参数。该成本属于加载，不是每步训练；初始化峰值和加载时间仍应单独报告。

若旧checkpoint只有按位置存储的master列表，需结合旧optimizer param-group/model-name映射建立FQN对应关系；无法唯一映射时拒绝加载，不使用模糊名称匹配。

### 8.3 从压缩 checkpoint 恢复

保存每个域的：格式版本、q/rho、当前编码scale、当前q版本、有效范围、FQN/专家ID、分片布局、DTS历史和计数。只保存q、或者保存q后重新跑amax生成新scale，都不是等价恢复。

同拓扑恢复直接加载原状态并发布对应q；不再次split、不清零rho。旧格式v1与零码点增强v2需要显式格式识别，不能靠dtype相同就混用。

改变TP/DP/EP或量化域后，按实际域判断能否直接重分片。旧TP shards若拥有不同scale，不能把raw q拼接后只保留一个scale。必要时分块merge成FP32，再按新域校准/编码；此为checkpoint转换路径，不进入常规每步forward。

### 8.4 BF16模型导出

延续原 `high_precision_val` 的导出含义：在保存时分块 `merge(q,rho,s) -> FP32 -> BF16`，写出模型checkpoint后释放临时量。不能长期缓存整网合并后的FP32值，也不能仅把 `q/s` 当高精度master导出。

训练恢复另保存压缩optimizer状态，以免从BF16模型导出物恢复时丢掉rho。若还需要导出“实际HiF8计算权重”的等效值，应标明它是 `q/s` 的另一种导出语义，不与master重建混淆。

<a id="forward-backward"></a>

## 9. forward、backward 与 MoE 的具体改动

### 9.1 哪些模块改，哪些模块保持原样

以实际替换器/quantizer注册表为准，不硬编码文档中的示例层名。应逐层核验：

| 模块 | 已经原生HiF8时的改动 | 不属于本轮的改动 |
| --- | --- | --- |
| Attention的Q/K/V或fused-QKV、输出projection Linear | 权重数据源切为publisher提供的q/scale/version | 不改变attention、RoPE、softmax或激活量化公式 |
| MoE expert FC1/FC2、grouped Linear | 按专家/实际量化域绑定q及scale，保留原grouped-GEMM布局 | 不改router、token dispatch/combine语义 |
| Shared expert、Dense MLP Linear | 仅在它实际是HiF8且更新backend受支持时覆盖 | 不因模块名含MLP就默认覆盖 |
| Norm、bias及其他原精度参数 | 不改 | 不新增HiF8 master |
| Embedding/LM head/tied参数 | 首版只在所有消费者都支持共享HiF8表示且已专项验证时考虑；否则保留原master | 不静默增加一份常驻BF16副本来绕过限制 |

“Attention用了HiF8激活”不等于其projection权重已经是HiF8。覆盖报告必须按weight及所有消费者判定。

### 9.2 forward权重准备段

要改的是已有低精度Linear的**取权重/量化缓存段**，不重写其GEMM计算。下面是新adapter的行为示意，不代表已知PanGu函数名：

```python
binding = master_registry.acquire_compute_weight(weight_id, expected_version)
current_stream.wait_event(binding.ready_event)
# 原GEMM继续执行，替换的只是权重及其真实metadata来源。
output = existing_hif8_linear_impl(
    activation, binding.native_q, binding.weight_inverse_scale,
    original_activation_metadata, original_output_policy,
)
```

实施时要做的事情：

1. 权重q已经由master提交生成，不能每个microbatch重新从master quantize。
2. 绑定当前版本的 `1/s`，而不是候选未来scale；更新原算子真正读取的metadata。
3. 将UINT8 carrier作为**原生HiF8编码**解释，不能直接 `.float()` 或按整数数值转换成HiF8；应通过原QuantizedTensor/native-q视图接口绑定。
4. 需要gather的rank等原参数同步完成，使用完整计算q；不能把optimizer local shard直接当完整GEMM权重。
5. 多个microbatch对同一q版本复用。若原forward仍会修改权重scale/重复quantize，需对已注册的published权重旁路这些动作；activation/gradient quantizer保持原逻辑。

当原 `model_param.copy_(main_param)` 触发隐式quantization时，新覆盖分支应绕过该copy，由publisher承担全部权重刷新、scale和缓存维护。仅“把copy删掉”而不发布metadata会导致forward读取旧值。

### 9.3 backward与激活重计算

backward中 dgrad 通常需要该前向版本的权重q/scale或转置表示。wgrad使用输入/输出梯度，其原有量化、累积精度和通信不变；不让rho参与任何GEMM。

需要审计并改造：

- autograd ctx保存/引用权重version及对应metadata，而不是在backward时临时读取全局“最新scale”。
- 当前宏步全部forward/backward/activation-recompute结束前，q_t不得被q_(t+1)覆盖。
- 如有权重转置或预打包cache，cache key必须包含权重版本。更新后由原框架重建/失效；不能把旧q转置与新scale组合。
- 对非转置不变的量化recipe，BWD列向量scale可能不是FWD行scale。首版仅覆盖已确认同一HiF8权重表示可服务相应消费者的路径；不把独立量化的BWD权重cache当普通transpose。
- activation/gradient的224量化目标保持原定义。若某个BWD实现还会将权重本身重新量化到另一目标域，必须核对并让B1/B2共同采用等价路径，不能只在候选中替换一个常数。

这里允许cache基于q的必要布局变换；额外q副本、搬运和cache重建成本都纳入显存与时间。不能以重新merge整张FP32/BF16权重作为常规backward的捷径。

### 9.4 两个实际MoE shape

| 完整NS shape | 元素数 | 单专家尺寸 | 单专家FP32权重 | 适配重点 |
| --- | ---: | --- | ---: | --- |
| 48×512×2560 | 62914560 | 512×2560 | 5 MiB | 实际expert域scale及packed layout映射 |
| 48×2560×1024 | 125829120 | 2560×1024 | 10 MiB | NS内部转置不代表持久权重也转置存储 |

这是用户提供的NS恢复shape，不自动代表当前rank实际持有的master元素数。commit仅写 `owner_slice`，使用NS已经按TP/DP截取后的update；FP32 master/q/rho的有效范围不能按全NS矩阵盲目分配。

若一个packed Parameter内有48个独立weight quantizer，worklist包含48个逻辑域，各有自己的current/encode scale；若原实现是整packed tensor一个scale，则按该域处理。不能为方便fused kernel擅自改变粒度。

DTS历史、checkpoint命名、参数gather packing均使用同一域映射。flatten只用于连续存储的索引，不改变GEMM视角或专家编号。

## 10. 参数通信、原有流水与事件依赖

### 10.1 直接写到正确的参数buffer

优先让commit的q输出就是原低精度参数gather/send buffer的owned view，避免“私有q写完→copy到发送buffer→再copy到模型”。接收buffer与模型参数若本来就是view，保留该结构。

如果旧q的持久性与grad-buffer复用冲突，需独立保留owned q shard，或调整buffer生命周期。该副本/搬运必须计账，不能宣称所有分布式情况下都只有一份q。

普通参数同步只同步新计算q及它实际使用的scale/版本。rho留owner；owner变化或恢复时通过optimizer-state通路搬迁。已启用 `fp8-param-gather` 时，不会因为master再压缩一次就把相同q通信再缩小一倍。

### 10.2 与原ChainedOptimizer流水结合

配置允许时，原代码已经有：

```text
child optimizer 0：原NS/update → master commit → q ready → start_param_sync
child optimizer 1：                                      原NS/update → master commit
```

先复用这个接点。不能假定child0一定是dense、child1一定是expert；顺序和同步group需从factory/运行报告确认。

进一步按bucket提前发布q，只能在验证所有rank的packing与collective顺序后实施。不要跳过空owner bucket；不要把MoE activation AllToAll、Muon的BF16 NS输入通信、参数q gather视作同一条通信。

### 10.3 事件表

| 消费动作 | 必须等待 |
| --- | --- |
| master读取/覆盖旧q | 当前宏步对旧q的forward/backward/recompute及旧通信读取完成 |
| master读取update | 原NS及TP/DP update路由完成 |
| master使用encode scale | 本轮选定scale的准备事件 |
| q参数同步读取 | 当前master commit的q写入事件 |
| forward读取完整q | 对应参数同步完成；scale/version与q匹配 |
| 下一轮读取rho | 上一轮rho写入完成，且旧scale slot未被提前复用 |
| checkpoint导出 | 同一版本状态写完并被冻结；必要通信结束 |

Python侧版本递增可以是异步元数据操作，但暴露的是带ready event的token，不是“可立即读取”的承诺。计算/通信stream使用局部事件，不以新增全卡同步来替代依赖。

本方案不需要把master更新提前到未裁剪梯度阶段。全局clip之前最多能预取旧状态，不能据此更新权重。首版的收益目标是替掉原master落盘/重复q刷新，并复用后续参数同步与其他optimizer工作的窗口。

<a id="launch-config"></a>

## 11. 配置与启动脚本如何改

### 11.1 配置解析器先扩展，不能把示例当当前可运行功能

当前 [config.py](../hif8_muon_dropin/config.py) 只接受 `master.storage="fp32"`，且拒绝未知key。实施时先扩展schema/defaults并绑定registry；下面是**待新增**配置。现在直接使用会报错，不应绕过校验。

建议新增 `master.integration`，默认 `"off"` 保持旧配置行为。匹配FP32对照和压缩候选均使用 `"pangu_hif8"`，以共用权重scale/q发布策略。

FP32匹配对照示例，拟保存为 `configs/master_fp32_matched.json`：

```json
{
  "schema_version": 1,
  "momentum": {"backend": "original"},
  "master": {
    "integration": "pangu_hif8",
    "storage": "fp32",
    "format_version": 1,
    "target_amax": 15.0,
    "scale_policy": "delayed_pow2",
    "scale_interval": 10,
    "amax_history_len": 16,
    "coverage_policy": "existing_hif8_muon_matrices"
  },
  "runtime": {"fallback": "error"}
}
```

压缩候选拟保存为 `configs/master_hif8_int16.json`，除 `master.storage="hif8_int16"` 外与对照相同。首版不打开HiF8 momentum，不打开实验性NS量化/Gram重排。这里的NS仍由原脚本 `--use-fused-muon` 和PanGu接口决定。

需要新增校验：integration off时禁止假启用压缩；不支持的wrapper/格式/量化域给出明确错误；FP32梯度/状态不降精度；q/rho/scale dtype正确；支持覆盖范围与实际报告一致。未覆盖原精度参数按原分支执行，不等于运行中静默fallback。

### 11.2 bash中的实际变更

以下只是待实施后的变更样例；**不是现在执行原训练脚本的命令**。原脚本和环境不在这轮文档任务中运行。

```diff
-export HIF8_MUON_CONFIG=/tmp/hif8_muon_dropin-a5-nan-diagnostics/configs/diagnose_fused_hif8.json
+# B1: master_fp32_matched.json；B2: master_hif8_int16.json
+export HIF8_MUON_CONFIG=/path/to/implemented/package/configs/master_fp32_matched.json

-export MUON_TIMING_ENABLE=1
+export MUON_TIMING_ENABLE=0
-export MUON_SHAPE_PROFILE_ENABLE=1
+export MUON_SHAPE_PROFILE_ENABLE=0
```

原来的legacy momentum env清理继续保留。原 `--fp8`、`--fp8-recipe hif8-dts`、history=16、interval=10、`--fp8-param-gather`、`--use-fused-muon` 和 `--save-bf16-model` 保持相同；新adapter只接管覆盖层的权重quantizer发布，不改变activation/gradient recipe。

`HIF8_MUON_TARGET=a5` 及编译路径需与实际目标一致。master新库需要对应构建入口与ABI/hash校验，提前编译加载；当前旧build目录不能被当作已经含master算子。后续安装/doctor还要新增master能力检查，缺失就报错，不在训练step内JIT。

正式吞吐对照应关闭两组相同的shape profiling和诊断打印。当前 `_muon_timing_finish_step` 会全卡同步；两个大shape还有独立debug打印，不能仅关闭shape Event开关就认为所有观测开销都已关闭。诊断轮与正式轮分开记录。

### 11.3 三组而不是只跑一个开关

| 组别 | momentum / NS | forward权重策略与参数通信 | master |
| --- | --- | --- | --- |
| B0 原实现 | 固定原高精度momentum与原NS | 现有DTS/rounding/cache原样 | FP32 |
| B1 匹配对照 | 与B0相同 | 与B2相同的pow2/nearest/delayed策略、q发布及gather | FP32 |
| B2 压缩候选 | 与B1相同 | 与B1相同 | q＋INT16 rho |

若原策略本来与新约定一致，B0/B1可在证明语义一致后合并。否则先看B0/B1的质量差别，再看B2/B1的master压缩净影响。存在更快且同语义的原生/编译FP32更新时，也列为B1对照；不能只挑未融合的慢基线。

所有组从相同高精度checkpoint、数据顺序和拓扑开始；未覆盖层不变。不能拿已经运行了一段HiF8 momentum的历史状态与新的FP32 momentum组混比。

## 12. 显存、带宽与零增时的验收口径

### 12.1 实际存储按唯一allocation计账

忽略少量scale/history，设本rank覆盖的owned元素数为n，原计算q的实际存储为Q：

```text
B1 = 4*n + Q
B2 = 2*n + Q + extra_owned_q

extra_owned_q = 0       若owned q可作为现有计算q的持久view
              n        若需额外保存一份owned q shard
```

因此实际可省2n或n字节，取决于q生命周期和别名；文档“FP32表示4B→q/rho表示3B，每参数省1B”是保守表示口径，不是所有分布式布局的完整账。

例如，**只有这两个shape恰好就是本rank持有的全部覆盖owned元素**时：

| owned元素数 | FP32 master表示 | q/rho表示 | 保守表示差额 | 若复用已有q可额外省掉的副本 |
| --- | ---: | ---: | ---: | ---: |
| 62914560 | 240 MiB | 180 MiB | 60 MiB | 最多再60 MiB |
| 125829120 | 480 MiB | 360 MiB | 120 MiB | 最多再120 MiB |

若这是NS聚合后的完整shape，要先按实际owner范围计算n，不能直接给每卡套这张表。保留原FP32 flat buffer、长期 `high_precision_val`、梯度伪装成master、额外BF16模型副本，都会改变结论。以storage指针/范围去重，并分别报告steady-state与初始化/保存/单步peak allocated、reserved。

### 12.2 为什么有机会不增加时间

固定已知scale、BF16 update、同一q直接供模型/参数buffer使用时，每参数逻辑读写：

| 路径 | 读 | 写 | 合计 |
| --- | --- | --- | ---: |
| 理想充分融合的FP32 master＋q刷新 | FP32旧master 4B＋update 2B | FP32新master 4B＋q 1B | 11B |
| 压缩master融合提交 | q/rho 3B＋update 2B | q/rho 3B | 8B |

11→8是理想逻辑字节预算，不是实际HBM profiler数据或27%的加速承诺。还要计算编码、amax归约、collective、布局/transpose cache、worklist、尾部、额外q副本与pack/unpack。原生多次操作可能有缓存命中，不直接按上述数字反推时间。

真正的机会是原训练本来就需要q刷新，压缩版将它并入master更新，并减少FP32 master落盘。没有减少momentum/NS的数学计算，也不能把这些公共阶段的其他优化收益只算给压缩组。

零增时验收对象是**采用相同权重前向策略的最快有效B1**，以及B2的完整iteration。目标为B2/B1不超过1.00；如果样本噪声不足以分辨，报告区间/轮次而不是宣布零开销。

### 12.3 需要记录的时间

- commit本身、amax finalize、必要scale同步、参数gather的完整区间与暴露等待。
- 整个optimizer wrapper：不能在inner `Muon.step()`结束就停止计时，漏掉main→model发布、DTS与参数同步尾部。
- 多rank训练采用最慢rank的iteration/窗口时间、tokens/s及固定batch/序列长度；保留必要的最终排空。
- forward首次cache重建、activation-recompute、weight transpose、checkpoint导出不能从整网账里消失。
- microbenchmark按238协议：固定同卡、每次被测完整调用前同stream完整256MiB驱逐，flush不计时；多stream包括各自flush与最终join。
- 真实训练保持其正常cache/流水行为，不在内部每个kernel之间插入flush；微基准与整网吞吐是两类证据。

<a id="implementation-checks"></a>

## 13. 实施顺序、验收与待补源码

### 13.1 推荐实施顺序

| 阶段 | 交付/完成条件 |
| --- | --- |
| 0：审计绑定 | 确认实际wrapper/factory、覆盖名单、q存储、所有消费者、量化域与同步组；明确DTS与文档规则的差异 |
| 1：FP32匹配对照 | 不压master，先让共同publisher与既定forward/cache/参数同步工作；验证B0/B1差别 |
| 2：算子 | 适配已有Kernel B到A5、补尾部、多域、正确队列与统计；对照相同格式参考 |
| 3：压缩master接入 | 创建时不分配覆盖FP32 master，统一梯度映射，末端commit与skip-copy接入；原momentum/NS不变 |
| 4：保存恢复 | BF16导出、q/rho checkpoint、FP32旧checkpoint迁移、DCP与恢复dtype/owner一致 |
| 5：整网验收 | 同数据/同初值/同拓扑的B0/B1/B2，loss、稳定性、峰值显存、最慢rank整步耗时全部记录 |
| 6：细流水 | 只有整合正确后再评估按bucket q发布；不同时改NS算法和通信路由 |

原始optimizer文件的“可以AST解析”只是静态条件；本文没有在Mac运行数值参考、仿真或训练。旧A5PR固定scale局部结果不能作为新A5整网验收。

### 13.2 验收矩阵

1. 格式/算子：原文A/B/C黄金向量、全部有限码点、正负rho端点、taper边界、零/近零、scale切换、非有限输入、尾部/不同owner offset。q/rho直接比较自身参考，merge值按规定FP32口径比较。
2. 改造等价性：B1接入前后相同权重/梯度；未覆盖参数与原实现一致；clip后的FP32梯度一致；同format的融合/参考状态一致。
3. 连续状态：至少2000步，固定/变化更新、跨零、固定/变化scale，包含FP32 master、q-only及q/rho三组。不把循环恢复初值的计时当长程检查。
4. checkpoint：恢复前后下一步q/rho、原momentum、版本及模型q一致；FP32状态没有因logical BF16参数被降精度；迁移/重分片单列。
5. 整网：B1与B2前反向都使用真实HiF8 q，更新算式/状态精度保持原实现；记录逐步loss与长期趋势。原T6的merged-weight前向不能替代此检查。
6. 性能/显存：完整wrapper、DTS、通信、forward/cache以及整步peak均计入；精度未过或有干扰的轮次不作为通过。

所有本项目精度参考和算子性能验收遵循工作区238 NPU协议，不用CPU/模拟器结果冒充设备验收。最终这份PanGu启动配置的整网质量/吞吐还需在实际训练环境建立证据。

### 13.3 还需要的源码与事实

现有三个文件足以定位主要改动，但还不能把新mode称为可一键启用。需要补齐：

- optimizer构建入口/配置：真实采用哪种外层wrapper、是否分布式master、子优化器顺序和overlap开关。
- `PanGu.models.low_precision.tensor` 及对应HiF8 weight quantizer、替换器和DTS更新逻辑：native q格式、rounding、scale域与cache字段。
- 实际 `DistributedOptimizer`/参数梯度buffer及 `start_param_sync`/完成依赖：q/grad是否复用、owned offsets、真实all-gather组。
- Linear/grouped-MoE Linear的forward/backward权重准备段、checkpoint模型导出入口；核对本文9节的具体绑定。
- 原 `clip_grads.py`、状态初始化/高可用接口：确认decoupled梯度与状态dtype保护。

这些模块在运行环境中有确定实现后，才能将本文的新adapter协议绑定为实际调用。不能用猜测的属性名提交训练开关。

在训练源码根目录可以先用以下只读搜索找到对应位置；`PanGu`路径按实际安装布局调整：

```bash
rg -n 'hif8-dts|fp8_dts_interval|fp8_param_gather|class (MXFP8Tensor|QuantizedTensor)' PanGu
rg -n 'def forward|def backward|quantize|cast.*fp8|transpose' PanGu/models/low_precision
rg -n 'start_param_sync|finish_param_sync|_copy_main_params_to_model_params|class DistributedOptimizer' PanGu
rg -n 'main_param|high_precision_val|_high_precision_init_val|decoupled_grad' PanGu
```

实现交付时，应把实际复用的master kernel与target-aware构建/加载入口纳入安装包。2026-11-11上传时，本文引用的旧 `moun_companding` 三份源码已按原字节复制到仓库内 `reference_sources/master_weight`，来源和哈希单独记录；这些参考副本不等于安装入口已接通。当前 `origin_code` 本身也不在旧源码发行清单中；请克隆当前实验分支审阅，不表示旧发行包已包含新master功能。

## 附录 A. 原算法需要明确的精度边界

### A1. 初始化与“rho=0”

`rho=0`只精确表示已经落在该HiF8网格上的权重。已有FP32/BF16原值应正确split；从q-only设rho0不是同一个高精度起点。源码当前对FP8初始化保留高精度值，首版应沿用该来源。

### A2. 零码点

原参考在 `q==0` 时将rho置0，merge也返回0。按固定 `s=64`、`w=2^-31` 代入公式，缩放值为`2^-25`，低于`2^-23`阈值，故原格式得到q=rho=0。重复的小更新可能因此湮灭；这是公式/源码分析，不是本轮NPU实测。

本文首版格式v1按原定义记录这一行为，不能据此宣称全域BF16无损。若要补零区间，可以提出单独格式v2：

```text
q == 0 时：
  h0 = 2^-23
  rho = clamp(round_even((w*s)/h0 * 32768), -32768, 32767)
  merge = (rho/32768) * h0 / s
```

此时rho携带微小权重的符号，非零q仍按原双侧gap规则；forward的q仍是0。**这只是待单独验证的格式提案，未实现、未获精度验收，也不是静默替换原规范。** 需要正负、跨零、最小非零码点边界测试和显式checkpoint格式版本；仍不能保证所有极小FP32数逐位还原。

### A3. scale、动态范围与gap

`floor`保证最大幅值经缩放落在目标区间，不保证所有更小元素都落在3尾数位区域。要保留DML、taper转折和两侧gap规则。过大的scale刷新间隔不能无条件保证没有溢出；有效范围、非有限状态和格式支持应在初始化/refresh/验收中检查。

不要把 `npu_quantize` 或通用cast的默认rounding/saturation当成规范已经实现。硬件路径必须对黄金向量，包括半距、最小值、最大有限值和溢出边界逐项验证。

### A4. T6能说明什么

原T6用store后的merged FP32权重参与forward，M/V和更新运算在double中，示例没有显式weight decay。这不等于本方案“前反向只读q、master更新保持原FP32算式”的真实路径。

原结果可以作为小规模存储仿真的参考，不能直接作为PanGu整网无损结论。新训练对照中，B1与B2都使用相同的真实HiF8 forward/backward、状态精度和decay；只有master表示不同。原文的数值不在本文中重新宣称为已复现。

## 附录 B. 源码索引与版本

本次分析快照如下；行号随后续修改会变化，以方法名和SHA为准：

| 文件 | SHA256 |
| --- | --- |
| [optimizer.py](optimizer.py) | `48dec14c94b5b51fd001cef6a48a0fa8fd33adc288dcb3d1148256cfba121664` |
| [muon.py](muon.py) | `2c32dd514bc8e5a8f0133bfd0b7a7bdde1af7cdf1fd44493495fcc6f9eb75881` |
| [launch_pangu_hif8_dts_tp2ep2.sh](launch_pangu_hif8_dts_tp2ep2.sh) | `af27794947cca9a7e9a7a1b2de2ddb53c336de00e95a0025fde2474d36ae0f2a` |

参考入口：

- [算法原说明](../IMPLEMENTATION_CN.md)：q/rho/scale和R1–R6。
- [旧Kernel B](../reference_sources/master_weight/easyasc_kernels/master_weight.py)：局部FP32重建、decay/add、编码和tile amax。
- [旧master表示参考](../reference_sources/master_weight/clean_muon/master_weight.py)：初始化/merge，非热路径性能实现。
- [当前配置解析器](../hif8_muon_dropin/config.py)：尚只支持FP32 master。
- [当前队列桥接](../hif8_muon_dropin/queued_launch.py)：新master算子需明确扩展，不能假设已有绑定。
- [当前checkpoint mixin](../hif8_muon_dropin/checkpoint.py)：现有保护仅针对momentum q/scale，不能替代新master及原FP32状态保护。

本文没有修改以上三个origin源文件，没有增加可用master配置，也没有构建/执行新的NPU算子。完成的是算子契约、源码拟改位置、scale/加载/前反向/通信/保存的接入设计；实现与验收按13节逐项推进。
