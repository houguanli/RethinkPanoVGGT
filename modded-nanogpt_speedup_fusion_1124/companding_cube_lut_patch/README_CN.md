# nanoGPT HiF8 companding：加入 code256_int32

适用于已经安装 muon_mechanism_v2_step0_1000 的 modded-nanogpt Ascend 项目。支持从之前的 cube/LUT 修改包直接升级，也支持首次安装。只修改 records/track_3_optimization/hif8_codec.py，并添加 companding_accel.py；不替换优化器、训练器、Newton–Schulz 或日志代码。

## 安装或升级

在项目根目录、没有正在运行本项目训练任务时执行。下载的新 zip 覆盖之前的同名 zip：

```bash
unzip -o nanoGPT_companding_cube_lut_patch.zip
python companding_cube_lut_patch/apply_patch.py --write-mode direct
```

direct 适配之前不允许 os.replace/rename 的挂载目录，直接写入并验证内容。也可加 --root /path/to/modded-nanogpt。结构不匹配、已有手动改动或备份不完整时会明确停止，不猜测覆盖。

首次安装保留 hif8_codec.py.before_cube_lut；从旧补丁升级还保留 codec、helper 和 manifest 的 .before_code256 副本，原始备份不变。重复安装不会重复打补丁。

## 三种模式

| 参数 | 正向 | 解码与反向 | 输出 |
|---|---|---|---|
| pow | sign(x)*abs(x)**3 | 原生 BF16 dequant → FP32 → signed pow(1/3) | FP32 |
| cube_lut | x*x*x | 原生 BF16 dequant → 65536 项 BF16 位模式 LUT，INT64 索引 | FP32 |
| code256_int32 | x*x*x | 原始 HiF8 字节 → 256 项立方根 LUT，INT32 索引 → 乘 group scale**(1/3) | FP32 |

三者均保留原来的 BF16 quant 输入、原生 npu_dynamic_quant、HiF8-G128、scale 计算和 padding/裁剪。仅支持 HiF8，不修改 MXFP8 codec。加速模式要求 gamma=3；pow 保留其他 gamma 的支持。关闭 companding 时仍走原来的线性 Q/DQ。

code256_int32 的每个 tensor 解码不再调用 npu_anti_quant。第一次使用每个 device 时，使用单位 scale 对全部 256 个码做一次原生 BF16 解码，在 CPU FP64 中求立方根并转 FP32，缓存 1 KiB 表；以后所有层、所有 iteration 共用，不是每个 tensor 建表。scale 的立方根仍需按 tensor 当前的各 group 计算。原训练器的启动 codec 自检会触发首次初始化；若你移除了自检，应排除最初几步的初始化开销。

这是未融合的 PyTorch 实现，仍创建全尺寸 INT32 索引和 FP32 输出。公式为 cbrt(D(q))*cbrt(scale)，绕过原生 dequant 的 BF16 中间舍入；与旧路径不逐位一致，不能仅凭单算子误差就保证训练 loss 不变。

## 同配置对比

先对比你当前的 cube_lut 和新的 code256_int32，按顺序运行，等一组结束再运行下一组：

```bash
bash companding_cube_lut_patch/run_companding_ab.sh cube_lut
bash companding_cube_lut_patch/run_companding_ab.sh code256_int32
```

如需原始 pow 对照：

```bash
bash companding_cube_lut_patch/run_companding_ab.sh pow
```

默认 HiF8-G128、gamma=3、seed=1234、micro batch=16、warmup_steps=0，每步打印，机制诊断/量化诊断/内存审计关闭，PROFILE_OPTIM=0。保留原训练总步数/LR 日程，不设置 TRAIN_STEPS；机制 v2 的 early-stop 在第 1000 步停止，并保留最终 validation。清除 RESUME_FROM 和 SAVE_AT，确保从头比较；沿用原卡选择、数据路径、输出路径。启动器运行已有 launch_nanoGPT.sh，若不存在则运行 launch.sh。

先跑 100 步确认：

```bash
STOP_AT=100 bash companding_cube_lut_patch/run_companding_ab.sh cube_lut
STOP_AT=100 bash companding_cube_lut_patch/run_companding_ab.sh code256_int32
```

若需要现有优化器整体计时，两组均设置 PROFILE_OPTIM=1：

```bash
PROFILE_OPTIM=1 bash companding_cube_lut_patch/run_companding_ab.sh cube_lut
PROFILE_OPTIM=1 bash companding_cube_lut_patch/run_companding_ab.sh code256_int32
```

它会增加项目已有的同步计时开销，不与 PROFILE_OPTIM=0 的结果混比。本补丁不添加分阶段计时或每步同步；分阶段耗时继续使用 verify_hif8_inverse.py 单算子脚本判断。

## 会看到什么

```text
[COMPANDING_AB] impl=code256_int32 step_logs=1 mechanism_diag=0 ...
[COMPANDING_IMPL] impl=code256_int32 gamma=3.0 forward_FP32=1 native_HiF8_quant=1 native_dequant_per_tensor=0 LUT_bytes=1024 index_dtype=int32
[CODE256_TABLE] initialized=1 bytes=1024 native_unit_decode=1 cached_per_device=1
```

随后保留原项目每步 loss、dt_ms 等输出。dt_ms 的范围由原训练器定义，不是单独 companding 时间。比较相同稳定步数区间的平均/中位时延，并检查 loss 和最终 validation。不要将原机制诊断的 FP32 任务作为 HiF8 pow 对照。原生 dequant 的 FP32 输出在你当前 NPU 上不受支持，本方案不尝试该路径。

不新增 profiling 或 benchmark 结果文件；原项目已有日志、metrics 和配置输出仍由原启动器负责。

## 切换与恢复

直接用 cube_lut 或 pow 启动即可切回对应实验路径，无须卸载。若要恢复第一次安装之前的原始 codec：

```bash
python companding_cube_lut_patch/apply_patch.py --restore --write-mode direct
```

这会恢复 .before_cube_lut，不是恢复到旧 cube_lut 补丁。安装器发现后续手动修改时拒绝覆盖。

## 验证范围

256 项码表、INT32 lookup 和乘 scale 立方根算法已在你提供的 Ascend950DT_9582 / torch_npu 2.12 日志中通过独立单算子验证。本修改包在本地验证了原始项目加机制 v2 的首次安装、从旧补丁升级、幂等、恢复、拒绝覆盖修改、三种启动参数和 Python/Bash 语法，确认优化器与训练器保持原内容。本环境没有 Ascend/torch_npu，未运行此集成版训练；训练时延与 loss 需用上述 A/B 任务确认。
