# A5 第 3 步 NaN：v0.2.0 诊断候选

> 2026-11-04 补充：v0.2.1 的 `cann_scaled` 对齐你提供的 NS 乘加流程，舍入点与旧后端不同；A5 NaN 仍未确认修复。新配置及逐轮检查见 [NS_ALIGNMENT.md](NS_ALIGNMENT.md)。下面保留 v0.2.0 历史结果与失败门槛。

用户现场：**A5，CANN 9.2.0，torch/torch_npu 2.12.0，gamma=2.5；目标机重新编译，HiF8 约第 3 步 NaN，FP32 正常。** 本轮无法访问该训练机，尚未确认现场根因或修复效果。v0.2.0 是诊断候选，不能当作目标训练已通过的版本。

## 发现并修订的实现缺口

- v0.1.0 固定使用 `easyasc.a5pr`，identity 也固定写 PR，缺少实际芯片核对。现在分开 `a5` 与 `a5pr`：EasyASC profile 分别为 32 AIC/64 AIV 和 28 AIC/56 AIV，模块名、缓存身份与实际设备匹配。
- 旧 HiF8 kernel 在部分 BF16/HiF8 cast 和 packed-store 中混用了 FP32 mask。Python simulator 直接报 `mask register lane mismatch`；改成对应 dtype 的 mask 后数值模型可执行。**这还不是现场 NaN 根因的证明。**
- 零值现在先选成 1 再执行 log，之后恢复精确零，避开 `ln(0)`；向量除法显式选 `PRECISION_0ULP_FTZ_FALSE`。没有用 nan_to_num、裁剪或改 gamma 来隐藏异常。
- 反量化显式传 `src_dtype=torch_npu.hifloat8`。238 旧栈实测隐式/显式都把 0x08 解成 1.0，所以它也不是已确认的现场根因。
- 新增逐阶段非有限值检测；默认验证每个压力场景连续 500 步，另有五条优化器路径各 500 步的固定合成回归训练。状态不在这些循环内重置。

## 更新到目标机

激活原来的 torch 2.12 环境并 source 实际 CANN 9.2 `set_env.sh`，然后使用诊断分支：

```bash
git fetch origin
git switch --track origin/ns-cann-scaled
bash install.sh --python "$(command -v python)" --target a5 --rebuild \
  --optimizer-file /path/to/training/optimizer/muon.py
```

原来用了自定义 `--build-dir` 时，更新也传该目录，训练继续设置相同 `HIF8_MUON_BUILD_DIR`。新的安装器可根据部署记录升级已安装的文件，保留最初备份；编辑过的文件仍会拒绝覆盖。先前若是手动拷贝、没有部署记录，请先备份并查看 `optimizer_changes.patch`，再手动替换或明确使用 `--allow-source-drift`。

`--target a5` 用于 Ascend950/950DT；PR 用 `--target a5pr`。默认 auto 只读 npu-smi，不创建 NPU context。运行时还会核对梯度所在实际设备；以设备报告为准。编译、ABI 检查通过不等于数值通过。不要搬运旧 `.so`。

从 NaN 之前的正常 FP32 checkpoint 起跑。已经坏掉的参数/动量不能靠切换后端恢复。Master 和通信路径保持原样，诊断时关闭通信 overlap。

## 先定位第一处异常

原来的训练命令不变，按顺序切换下列配置：

| 配置 | 动量 | NS | 目的 |
| --- | --- | --- | --- |
| `configs/diagnose_native_hif8.json` | 原生 HiF8 | 原始 NS | 原生接口/压缩算法是否已经出问题 |
| `configs/diagnose_fused_hif8.json` | EasyASC HiF8 | 原始 NS | 仅引入融合动量后是否出问题 |
| `configs/diagnose_fused_hif8_ns.json` | EasyASC HiF8 | 原生融合 NS | 再区分 NS 融合 |

```bash
export HIF8_MUON_CONFIG="$PWD/configs/diagnose_fused_hif8.json"
# 执行原来的训练启动命令。
```

默认前 10 步检查更新前参数/梯度、旧 q/scale、原生解码动量、更新后的动量、NS 输入、各轮 NS 的归一化/Gram/多项式/输出、新 q/scale、更新后的参数。融合寄存器中间量无法从 Python 直接查看，因此融合动量检查其输入、NS 输出和写回状态。

首次异常抛 `FloatingPointError`。`runs/diagnose_*/` 下按 rank/PID 保存 JSONL，含 step、group、参数序号、shape、dtype、异常数；同时保存错误张量及进入动量前的状态 `.pt`。

- `state.muon_buffer_q.fused_after`：编码写回已有 HiF8 NaN/Inf 码值。
- `state.muon_buffer_scale.fused_after`：新 scale 非有限或负值。
- `ns.input`：送入 NS 前已经异常。
- `ns.0.gram` / `ns.0.polynomial` / `ns.0.output`：对应 NS 轮次首次异常。
- `parameter.after`：更新后参数已坏。
- `gradient.before`：进入优化器前梯度就坏，需要结合前一步参数与前反向排查。

HiF8 码值 0x80=NaN，0x6f/0xef=±Inf。零 scale 不直接算异常。诊断有扫描、同步、快照成本，**不能用诊断配置测速**。`diagnostics.max_steps=0` 检查全部步骤。

## Simulator 与长测

```bash
python -m hif8_muon_dropin simulate --target a5 --steps 100 \
  --output runs/a5_simulator_01
python -m hif8_muon_dropin validate --physical-card 1 --steps 500 \
  --output runs/a5_npu_01
```

卡号改为目标机真实空闲且允许的物理卡；238 仍禁止物理 0。NPU 检查逐调用同 stream 清 256 MiB，保存设备、版本、源码、计数和干扰。目标长测还包含刻意注入坏梯度/q/scale/NS 输入，验证诊断是否能找对首次异常阶段。

Simulator 实际运行 EasyASC `OpExec(..., simulator=True)`，覆盖零组、1e-30/1e-18/1e-15/普通幅度、正负值及连续状态。HiF8 cast 有专门格式模型，但 `ln/exp/div` 主要用 CPU PyTorch，不复制 CANN 9.2 的全部近似、FTZ 和编译行为；此探针仅模拟一个 core 的小输入。**模型通过不能当作 32-core launch、A5 真机精度或耗时验收。** 目标机有 CANN 9.2 CANNSIM 时可再做同版本指令级模拟。

## 本轮结果如何解读

- A5 value model 已完成每种幅度 100 步，未出现非有限值；末步普通幅度相对独立编码状态参考的 NS 输入 L2 约 0.0941%。这是 CPU 数值模型诊断。
- A5 与 A5PR 两个 profile 均在现有 CANN 9.1 环境编译成功；A5 kernel 没有在 PR 卡上运行。**不是用户 9.2/2.12 栈的编译/运行验收。**
- PR 第一次修订回归中，第 4 步融合/原生 HiF8 参数 L2 约 0.5858%，超过旧技术门限 0.5%。该失败保留；验证继续收集稳定性与 checkpoint 结果，最终存在精度门限失败时返回退出码 2，不会打印通过。
- 最终 PR 回归固定物理卡 6、Ascend950PR_957b、128 GiB；10 个状态场景各 500 步（原生/融合两路），五条合成回归训练路径各 500 步，全部保持有限。首次异常检测包含真实优化器 pre/post hook。没有观察到同卡其他进程，flush/call 配对一致。第 5 步参数技术门限仍失败（约 0.6180% > 0.5%），程序退出码 2；没有因稳定性通过而覆盖精度失败。
- [PR 连续状态结果](validation_data/pr_stability_20261103.json) 与 [A5 value-model 结果](validation_data/a5_simulator_20261103.json) 分开记录源码和数据。没有 NaN 与精度门限通过是两个不同结论。两者都不是目标 A5/9.2/2.12 的真实训练验收。

合成回归的 loss 仅用于发现状态累积的非有限值，不是用户真实模型 loss 精度证明。最终仍需目标 A5 上的同 checkpoint、同数据训练，按 `LOSS_ACCEPTANCE.md` 看 loss、收敛与断点，再评估关闭诊断后的整步耗时。

