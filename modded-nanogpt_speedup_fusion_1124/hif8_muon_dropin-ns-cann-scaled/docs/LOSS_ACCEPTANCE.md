# 真实训练 loss 验收

**当前还没有真实训练 loss 数据，因此本包不能宣称 loss 已通过，也不能用参数相对 L2 推算 loss 偏差。** 本轮开发机测试的是随机矩阵上的算子/优化器行为；你的真实模型和数据在外部环境，需要在那里跑以下对照。

## 先固定对照条件

每组从同一个高精度 checkpoint 恢复，包含参数、优化器、学习率调度器、随机数和数据迭代进度；保持数据顺序、seed、全局 batch、梯度累积、并行拓扑、BF16/FP32 设置、NS 轮数、LR、weight decay、梯度裁剪等一致。每步对比同一个 loss 字段、同一种归约方式及日志 rank，不能把不同 batch 的 loss 直接相减。

压缩 checkpoint 的编码参数受保护。为避免已有压缩状态影响这轮 A/B，推荐使用同一个原始高精度 checkpoint 起跑，或先通过本替换版恢复并保存为高精度状态。

建议依次跑下面的组，使用现有训练命令和日志，不改训练 loop：

| 组 | 配置 | 目的 |
| --- | --- | --- |
| A | baseline.json | 原始行为 |
| A2 | baseline.json，再独立跑一次 | 测量原来训练本身的重复运行波动 |
| B | fp32_fused.json | 看融合高精度/NS 本身是否改变 loss |
| C | hif8_fused.json | 与 B 相比，主要看动量压缩/融合差别；与 A 比看最终方案 |
| D，可选 | hif8_fused_overlap.json | C 通过后再单独检查通信调度变化 |

先用短训练排查 NaN/Inf、突变、断点续训和明显偏移，再延长到有代表性的训练区间看收敛。短区间 loss 接近不代表长期收敛相同。gamma=1、2.5 等配置应分别保存日志和报告，不混在同一个曲线中。

## 读取原有日志

工具支持每行一条 JSON，字段为 `step`、`loss`，可选 `rank`、`iteration_ms`、`tokens_per_second`、`peak_memory_mb`。也支持文本日志，通过正则指定实际字段。例如你的日志如果是 `step=123 loss=2.34`：

```bash
python scripts/compare_training.py \
  --baseline /path/to/A/train.log \
  --candidate /path/to/C/train.log \
  --control /path/to/A2/train.log \
  --pattern 'step=(?P<step>\d+).*?loss=(?P<loss>[-+0-9.eE]+|nan|inf)' \
  --start-step 100 --end-step 1100 \
  --output runs/loss_A_vs_C
```

这是日志格式示例，请把正则改成你的实际 Pangu 日志。JSONL 输入直接省略 `--pattern`。例如实际字段是 `lm loss`，应明确匹配该字段，避免选中 aux loss。多 rank 混在一起时应提供命名 `rank` 分组或预先选择同一个日志 rank；工具对重复 step 默认报错，避免无意覆盖。

默认要求两个日志的 step 集合完全一致。用 `--start-step/--end-step` 选择共同区间；`--allow-unmatched` 是显式选择只比共同 step，报告会列出缺失 step。只在 baseline 有相同 step、batch、归约语义时解读偏差。

若希望绘图，在分析环境安装 matplotlib，然后加 `--plot`；不需要在训练环境安装绘图库：

```bash
python scripts/compare_training.py \
  --baseline /path/to/B/metrics.jsonl --candidate /path/to/C/metrics.jsonl \
  --output runs/loss_B_vs_C --plot
```

输出文件：

- `summary.json`：逐步绝对/相对偏差的均值、median、p95、最大值，带符号偏差、最后 50 步的偏移，NaN/Inf，以及可选的 A/A 重复运行对照。
- `aligned_loss.csv`：每个共同 step 的两组 loss、绝对/相对偏差；如日志包含耗时/吞吐/显存，也一并保留。
- `loss_comparison.png/.svg`：两条真实 loss 曲线和带符号相对偏差曲线，仅在 `--plot` 时生成。

相对偏差计算为 `(candidate_loss - baseline_loss) / max(abs(baseline_loss), floor)`，默认 floor=1e-12。接近零的 loss 要同时看绝对偏差。工具只是对**已由训练设备计算并记录的 loss**做日志统计，不在 CPU 上生成参考模型数值。

## 如何判定

先看 C 对 B，再看 B 对 A 和 A 对 A2：这样能区分动量压缩、NS/高精度融合、训练原有波动。重点看偏差是否持续偏向一侧、后段是否扩大、是否影响最终收敛，同时看 loss spike 和 NaN/Inf。

默认只报告数值，`acceptance=not_set`。**尚未约定 loss 的通过阈值**；同事的 BF16 NS 经验不能直接作为本 HiF8 动量方案的验收结论。如果你决定要求“每个匹配 step 的相对 loss 偏差最大值不超过 0.1%”，可以显式加 `--relative-limit 0.001`；这只是该阈值的用法示例，不是本包已经达到的结果。超阈值或出现非有限 loss 时工具返回非零退出码。

最终结果表至少同时包含以下各项：

| 验收项 | 当前状态 |
| --- | --- |
| A/A 训练波动 | 待真实训练 |
| B/A：融合高精度和 NS 的 loss 差异 | 待真实训练 |
| C/B：HiF8 动量的 loss 差异 | 待真实训练 |
| C/A：最终方案的 loss 曲线与收敛 | 待真实训练 |
| optimizer step、最慢 rank iteration、tokens/s | 待真实多卡训练；已有单矩阵微基准另列 |
| peak allocated/reserved HBM、持久动量状态 | 待整网测量；已有单矩阵动量状态实测另列 |
| 同配置 checkpoint 恢复后的 loss 连续性 | 待真实训练；已有单矩阵 checkpoint 验证 |

loss、耗时、显存三项都需要满足目标，才能判断这版方案是否值得接入。
