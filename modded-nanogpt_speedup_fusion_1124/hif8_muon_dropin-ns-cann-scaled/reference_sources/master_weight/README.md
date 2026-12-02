# Master weight 参考源码

日期：2026-11-11。这里保存原工作区 `moun_companding` 中三份源码的逐字节副本，让同事在本仓库内直接查看算法和旧融合原型；来源和 SHA256 见 [SOURCE_MANIFEST.json](SOURCE_MANIFEST.json)。

| 文件 | 用途 |
| --- | --- |
| [clean_muon/master_weight.py](clean_muon/master_weight.py) | NPU 张量参考 split/merge、原生 HiF8 位编码和 gap |
| [clean_muon/hif8.py](clean_muon/hif8.py) | 仅参考 `initialize_master_weights`、`update_master_weights_` 两个 master 接口 |
| [easyasc_kernels/master_weight.py](easyasc_kernels/master_weight.py) | 旧 A5PR Vector Kernel B，tile 内重建、FP32 更新、q/rho 编码和 amax |

这些文件不由现有 `install.sh` 自动构建/接入，也不是 A5 整网已验收实现。旧 Kernel B 的 target、mask/tail、TorchNPU 队列、统计和多域接口需要按交接文档适配。不要将 `hif8.py` 中旧 momentum/NS 示例整段替换到当前训练；本轮保留原 FP32 momentum 和原 CANN NS。

接入和验证步骤见 [整网交接文档](../../docs/MASTER_WEIGHT_FULL_NETWORK_HANDOFF_CN.md)，逐函数改动见 [详细适配设计](../../origin_code/MASTER_WEIGHT_INTEGRATION_CN.md)。
