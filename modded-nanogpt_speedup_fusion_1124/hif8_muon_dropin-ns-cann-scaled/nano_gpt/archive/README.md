# 原始输入与历史文件

- `input_20261123/`：本次接入前的优化器、codec、companding、训练入口和诊断代码原件。
- `history/`：原目录的 `.before_*` 备份和历史码表补丁清单。
- `notebook_checkpoints/`：原 `.ipynb_checkpoints`。
- `source_snapshot.json`：原始文件哈希及归档位置。

这些文件保留用于核对原始数学和调用方式，不参与当前训练。旧 CUDA 训练脚本放在 `../reference/train_gpt_simple.py`。
