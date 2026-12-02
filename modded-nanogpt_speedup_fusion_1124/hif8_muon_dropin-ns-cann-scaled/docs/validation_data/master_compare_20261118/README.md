# Master完整更新公平对照：2026-11-18

最终master库为build_v12，独立融合FP32控制为fp32_control_build_v6。所有实际精度与计时均在238物理卡1执行：Ascend950PR_957b，npu-smi HBM容量131072MiB，CANN9.2、torch/torch_npu2.10。逻辑NPU0到物理卡1的映射见各运行的device_mapping.json；物理卡0没有使用。

| 路径 | 用途和验收范围 |
| --- | --- |
| `evidence/master_compare_final_v12_card1/` | 最终两个大shape、22个入口各3×31正式样本、500步FP32更新对照、80组固定尾部、两种dynamic视图；complete=true、无外部进程干扰、flush/call成对 |
| `summary.json` | 对最终原始样本求均值的汇总，记录原始报告SHA256；不是新的数值参考执行 |
| `evidence/master_tail_fix_accuracy_v12_card1/` | 修订后的current/delayed各2000步；q/rho/scale/重建逐位对齐，9/128历史、尾部amax、饱和/非有限值拒绝 |
| `build_v12/master_build.json` | 生产master库的源码、CANN、ABI和library SHA；不交付跨机so |
| `fp32_control_build_v6/fp32_control_build.json` | 独立融合FP32基线的源码、ABI和library SHA |
| `evidence/master_installed_v024_current_card1/`、`evidence/master_installed_v024_delayed_card1/` | 源码目录外调用安装包，各30步，q/rho/scale及调度器保存恢复一致 |
| `install_script_v024_final.log` | 238 调用示例的安装记录，包含当时测试环境的遗留元数据处理及 v0.2.4 库清单校验 |
| `evidence/master_compare_formal_v12_fp32v6_card1/` | 首轮有效正式对照，尚未加入单行pertoken及2048列dynamic视图；保留原始样本，未与最终轮混合 |
| `evidence/master_compare_smoke_v6_card1/result.json` | 80组固定尾部和接口检查；只有3个正式小shape样本，不作大shape耗时验收 |
| `evidence/master_compare_smoke_v3_card1/result.json` | 作废：旧master在65元素输入漏掉前部amax，实际0.02而预期2 |
| `evidence/master_compare_formal_v11_card1/result.json` | 作废：首版尾部修订仍发生统计写回为零，未进入正式计时 |
| `evidence/master_compare_formal_v12_card1/result.json` | 作废：早期FP32控制缺少UB输出读完前的复用保护，大shape未通过q对照；未进入正式计时 |

每个参考、候选、预热及正式调用前，在同一stream完整读写256MiB缓冲；输入/state恢复在flush之前，flush不计时。NPU事件和同步host wall均保留。接口故意拒绝FP32 dynamic quant的探针在报告中明确记录；后续BF16调用和所有被接受数值均有限。

数值参考的权重、update和计算均来自该NPU；CPU仅保存张量字节/元数据及汇总已记录的计时样本。最终报告的10个源文件SHA与交付源码核对一致。BF16 dynamic的行视图和单行pertoken保持同一个全局scale，q逐字节相同，没有悄悄切换为每行独立量化。

发布包的安装脚本从源码目录外调用 pip。隔离环境验证了全新安装、带有 v0.2.3 源码元数据的升级，以及 pip 用户级安装。

性能解释、调用命令和精度表见 [master使用文档第9节](../../MASTER_CODEC_FUSED_CN.md)。本轮没有整网loss、max-rank iteration wall、通信掩盖、真实峰值显存或A5/torch2.12现场验收。
