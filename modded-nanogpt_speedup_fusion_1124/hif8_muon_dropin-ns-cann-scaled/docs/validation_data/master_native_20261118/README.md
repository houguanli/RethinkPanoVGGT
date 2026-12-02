# Master codec与论文定标：证据索引

当前验收版本为build_v10。物理卡1，Ascend950PR_957b、HBM工具容量131072 MiB，CANN9.2与torch/torch_npu2.10。A5/2.12、真实训练loss、峰值显存和通信重叠仍需实际训练验证。

| 目录 | 用途与结论 |
| --- | --- |
| `final/` | 最终2000步、FIFO/周期/margin、有限大amax压力测试、大shape q/rho及三轮冷缓存计时；只使用complete=true的数据 |
| `final_scale_edges/` | 与同卡旧版保存的FP32位模式比较，含次正规数 |
| `scale_edges_v8_baseline/` | 优化前NPU生成的q/rho/8种scale及expected_bits；CPU只搬运/保存位模式 |
| `scale_edges_probe.py` | 复现边界基准和候选比较的源脚本 |
| `final_installed_delayed/`、`final_installed_current/` | 最终包在目录外运行的接口与保存恢复检查 |
| `build/` | 构建清单与安装日志；记录库哈希，交接时不搬运so |
| `accuracy/` | 优化前v8数值验收，保留其原始source快照；不代表最终库哈希 |
| `timing_v8_probe/` | 优化前每shape3个正式样本的探测，非三轮正式最终数据 |
| `v9/`、`scale_edges_v9/` | 2次幂数学改写的中间验收；最终版另将均值改为先归一化求和，防FP32历史和溢出 |
| `installed_delayed/`、`installed_current/` | 优化前v8安装与调用记录 |
| `rejected/` | 作废的大计时及均值舍入诊断；不得计入最终性能表 |

旧v8大计时在逐项输出前长时间未完成，期间对自己的验证进程做过GDB诊断，故整轮计时作废并停止该进程。后续采用逐次NPU event、逐入口进度输出；eager rho/gap oracle默认只作数值对照，计时可显式加`--time-reference`。没有据此断言原耗时异常的唯一原因。

早期FP32均值诊断显示，原生ReduceMean与“先求和再除”在预热13样本时相差1ULP。最终实现按论文算术均值，用归一化后求和避免溢出；直接scale控制量记录3e-6容差及实际误差，q/rho/master重建对照仍要求逐位一致。

每次完整被测/参考调用前，同一stream读写256MiB缓冲，flush不计时；输入恢复在flush前。报告包含设备映射、型号/HBM、source_sha256、flush/call计数、样本与外部进程监控。`complete=false`、`interference_detected=true`或计数不匹配的运行无效。
