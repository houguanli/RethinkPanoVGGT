# Muon 原生 HiF8 机制诊断 v2（Step 0–1000）

目的：在**同一条 FP32 训练轨迹**、同一个矩阵的**同一份 FP32 Momentum 和梯度**上，比较原生 HiFloat8+FP32 Scale（G=128）与 HiFloat8+Scale+Companding（γ=3）。真实训练计算保持 FP32，不向参数或 Momentum 注入额外量化噪声。不会将这个反事实单步诊断冒充成独立 HiF8 训练轨迹。

## 1. 安装 / 升级

把压缩包上传到 `modded-nanogpt_1105` 根目录，运行：

```bash
unzip -o muon_mechanism_v2_step0_1000.zip -d muon_mechanism_v2_tools
python muon_mechanism_v2_tools/install_muon_mechanism_v2.py
```

若旧版 `muon_mechanism_probe` 已安装，**只替换诊断模块**，保留原 `muon_npu.py`/`train_gpt_npu.py` 的训练与诊断钩子。若旧版未安装，先通过包含在压缩包中的 v1 安装器添加默认关闭的诊断钩子。安装失败不会自动猜测修改位置。安装后的训练脚本不需要替换。

## 2. 在 Ascend 4 NPU 上从 Step 0 跑到 1000

可直接运行预置启动器：

```bash
bash muon_mechanism_v2_tools/run_mechanism_1000.sh
```

或手动指定参数：

```bash
# 确保使用空闲的 NPU 组与独立 MASTER_PORT；launch_nanoGPT.sh 决定具体使用哪 4 张卡
MUON_MECH_DIAG_EVERY=10 \
MUON_MECH_MAX_MATS=0 \
MUON_MECH_GAMMA=3.0 \
MUON_MECH_STOP_AT=1000 \
MODE=baseline \
STATE=fp32 \
COMPANDING=0 \
GROUP_SIZE=128 \
WARMUP_STEPS=0 \
SEED=1234 \
LOG_EVERY=1 \
RUN_NAME=fp32_mechanism_step0_1000_g128_gamma3 \
MASTER_PORT=6015 \
PYTHONDONTWRITEBYTECODE=1 \
bash launch_nanoGPT.sh
```

**启动前需确保**脚本内 `unset RESUME_FROM` 生效；不额外传 `--resume-from`；没有环境变量 `TRAIN_STEPS=1000`，因为要保留 3250 步的原学习率日程。默认 Stop at Step 1000，并额外运行一次 Step 1000 的 Validation（由 `MUON_MECH_FINAL_VAL=1` 控制），不保存 checkpoint；不会创建 Checkpoint 子目录。如果脚本用同名覆盖日志，绝不同时启动同名任务。

日志仍然只有 `logs/<RUN_NAME>.log`。配置、训练 `metrics.csv` 仍写在 `/temp/f84454966/nanogpt_runtime/<RUN_NAME>/`。诊断每10步打印在 `rank0` 管理的全部 Muon 矩阵上，每个矩阵输出两行：`hif8` 与 `hif8_compand`。如计算开销较大，可把 `MUON_MECH_MAX_MATS=8` 限制为 Rank0 的前8个矩阵，或将 `MUON_MECH_DIAG_EVERY=20` 降低采样频率。当前仅覆盖 Rank 0 所拥有的矩阵（大致为 Muon 矩阵的 1/4，覆盖多层）；其他 Rank 没有诊断以避免多进程同时写日志。

**所有诊断项：** Momentum norm / grad norm / ||grad||/||momentum|| / Momentum max & mean abs；Momentum relative L2、Cosine、small/large magnitude mean absolute error、非零项符号翻转比例；Nesterov 输入 relative L2 与 cosine；真正 12 次 BF16 Newton–Schulz 后更新 relative L2、Cosine、RMS difference、norm ratio；每组 scale mean/max、持久状态理论 bytes。并记录矩阵名、shape、group size、gamma、step、timestamp。没有指标会被编造，所有值均来自当前 NPU 实算。

**注意**：这会触发大量额外 NPU 算子与同步，不要拿本次吞吐量与正常训练比性能。前 Step1 的零动量 Cosine 无数学意义，会记录 `nan`，分析时自动跳过。

## 3. 生成统计和全部曲线

在 Ascend 机器或者将 `.log` 下载到本地笔记本后运行（绘图环境需 `numpy`、`matplotlib`）：

```bash
python muon_mechanism_v2_tools/plot_muon_mechanism.py \
  logs/fp32_mechanism_step0_1000_g128_gamma3.log \
  --out /temp/f84454966/nanogpt_runtime/fp32_mechanism_step0_1000_g128_gamma3/figures
```

将之前完整训练的 FP32 / HiF8 / Companding 日志也拿来进行 Loss 轨迹对比：

```bash
python muon_mechanism_v2_tools/plot_muon_mechanism.py \
  logs/fp32_mechanism_step0_1000_g128_gamma3.log \
  --baseline /path/to/fp32_baseline.log \
  --hif8 /path/to/hif8_from0.log \
  --compand /path/to/hif8_compand_from0.log \
  --out /temp/f84454966/nanogpt_runtime/fp32_mechanism_step0_1000_g128_gamma3/figures
```

两种输入格式都支持：原始 `[TRAIN] step=1 loss=...`，或新式 `[时间] iteration 1/3250 | ... | lm loss: ...`。Validation 也可解析；目前画出的 Loss 对照图显示的是 Training Loss。不同 Run 必须在**相同 Step / Seed / 数据顺序 / 训练总步数 & 学习率日程**下才有合理的逐步可比性。

产生：
- `01_mechanism_overview.png/.svg`: Momentum / Nesterov / NS Rel-L2 与 NS angular error
- `02_magnitude_and_norms.png/.svg`: 小/大幅度误差、符号翻转、NS 更新幅度
- `03_phase_comparison.png/.svg`: 四阶段比较（1–100 / 101–375 / 376–700 / 701–1000）
- `04_tensor_heatmap.png/.svg`: 每个矩阵 Companding 改善幅度热图
- `05_paired_scatter.png/.svg`: Momentum 与 NS 误差相关性 / 配对改善散点
- `06_loss_comparison.png/.svg`: 三组真实训练 Loss 与相对 FP32 的误差（若提供对应日志）
- `07_validation_loss.png/.svg`: 各次 Evaluation 的 Validation Loss（若有）
- `08_error_amplification.png/.svg`: NS 误差放大倍数、梯度/动量比例、动量最大值的时间演化
- `all_matrix_metrics.csv`、`step_mean_metrics.csv`、`phase_summary.csv`、`loss_phase_comparison.csv`（如提供 Loss 日志）
- `analysis_report.txt`: 匹配样本数、分段均值、Companding 胜率。

绘图目录**不要放在 `logs/` 内**，保持项目 `logs/` 只有 `.log` 文件。

## 4. 机制解释的边界

1. 这里是 FP32 参考轨迹上的**单步反事实量化**，不是两组真实 HiF8 训练的实时量化状态。
2. 可回答 Companding 是否提高 Momentum / Nesterov / NS 的数值与方向保真度，但不能单独证明是其导致 Loss 长期改善。
3. 步/矩阵之间高度相关，图中“胜率”不等价于独立统计学显著性。
4. FP32 Momentum 的更新方程采用 `m.lerp_(g,1-mu); u=lerp(g,m,mu)`，NS 使用代码原生 BF16 12 次迭代；不要替换为 SVD 或浮点精确 polar 投影，因为那不是当前训练实际算法。
5. Gamma=3 只作用于 Companding，普通 HiF8 支路等效 γ=1。Scale 位于 Companding 域，不能将两种 Scale 数值直接比较。
6. 诊断代码在本地通过 Python 语法与 CPU 模拟 codec 测试，但 HiFloat8 原生编解码功能必须在真实 Ascend 硬件上确认。
