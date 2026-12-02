# Modded-NanoGPT Track 3 — offline Ascend NPU research port

**Read [README_NPU_CN.md](README_NPU_CN.md) for complete Chinese setup and reproducibility notes.**

After uploading this folder to the server:

```bash
# Small 4-NPU synthetic hardware sanity check (no FineWeb data needed)
bash launch.sh

# Official FineWeb shards are required for meaningful baseline training
MODE=baseline STATE=fp32 RUN_NAME=baseline bash launch.sh
MODE=baseline STATE=hif8 RUN_NAME=hif8 bash launch.sh
MODE=baseline STATE=hif8 COMPANDING=1 GAMMA=2.0 RUN_NAME=companding bash launch.sh
```

`launch.sh` intentionally does **not** clear `/dev/shm`. Run in an existing compatible CANN / torch_npu installation. The HiF8 codec is native Ascend HiFloat8 and fails rather than falling back to simulated INT8.

This package is a **self-contained adapted Track 3 subset**, not a full upstream GitHub repository clone. Source reference: https://github.com/KellerJordan/modded-nanogpt/tree/master/records/track_3_optimization
