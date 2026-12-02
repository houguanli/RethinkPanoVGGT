# Code256 完整动量融合原始记录

主说明：[融合范围、对照表和整网接入](../../CODE256_FULL_MOMENTUM_CN.md)。

- `full_m224_g128_n125829120_card6_a1`：group128 / 125,829,120元素，三轮完整动量对照。
- `full_m224_g128_timing_card6_a1`：group128 / 65,536、1,048,576、62,914,560元素，三轮完整动量对照。
- `full_m224_g128_precision500_card6_a1`：group128 / 连续500步，不恢复状态。
- `full_m224_g512_n125829120_card6_a1`：group512 / 大buffer与连续500步。
- `full_m224_g128_more_card6_a1` 至 `a4`：同卡其他进程或监控异常导致作废，未用于统计。
- `smoke_card6_v1`：小样本接口检查，不用于正式性能表。
- `getter_triage`：物理卡1上的独立 Q/DQ 和 getter 诊断，边界与完整动量不同。
- `build_v1`：950PR 编译记录及生成源码；`build_a5_compile_only_v1`：A5目标编译检查，没有A5运行证据。编译二进制不随源码包分发。
- `summary.json`：只汇总四个有效完整动量轮。每项保留93个样本的均值、中位数及同步host wall均值；原始样本见对应 `result.json`。

完整动量对照都固定238物理卡6、同一规格，FP32输入、gamma3、m224、beta0.95。所有参考计算和逐位检查均在NPU上执行；每次调用之前同stream读写完整256 MiB，驱逐和输入状态恢复不计时，量化写回计时。每轮保存映射、运行时规格、源码与库哈希、flush/call计数和进程监控。

历史cube_lut与Code256解码数值不同，前者只与自己的原生参考逐位比较。本记录没有NS、AllToAll、backward或训练loss，不证明A5整网零增时。复现需按主说明在对应训练Python/CANN重新构建。
