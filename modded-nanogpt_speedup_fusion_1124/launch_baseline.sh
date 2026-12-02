#!/usr/bin/env bash
# Self-contained Track 3 benchmark port for CANN + torch_npu.
# Basic run: bash launch.sh                         # 4-NPU synthetic smoke test
# Real run:  MODE=baseline STATE=fp32 bash launch.sh
# HiF8 run:  MODE=baseline STATE=hif8 bash launch.sh
# Companding MODE=baseline STATE=hif8 COMPANDING=1 GAMMA=2 bash launch.sh
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
mkdir -p logs

# NEVER execute rm -rf /dev/shm/*: this is shared and can disrupt other jobs.
if command -v npu-smi >/dev/null 2>&1; then
  if npu-smi info 2>/dev/null | grep -qE 'python|pretrain|torchrun'; then
    echo '[WARN] Some NPU processes are visible; verify device availability:' >&2
    npu-smi info 2>/dev/null | grep -E 'Process id|python|pretrain|torchrun' >&2 || true
  fi
fi

if [[ -f /usr/local/Ascend/cann/set_env.sh ]]; then
    # Some images source CANN already. Re-sourcing is normally safe.
    source /usr/local/Ascend/cann/set_env.sh
fi

export ASCEND_LAUNCH_BLOCKING="${ASCEND_LAUNCH_BLOCKING:-0}"
# 避免多个训练任务的 HCCL 通信端口冲突
export HCCL_NPU_SOCKET_PORT_RANGE="auto"
export HCCL_HOST_SOCKET_PORT_RANGE="auto"
export GPUS_PER_NODE=4
# export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export ASCEND_RT_VISIBLE_DEVICES=4,5,6,7

export VC_WORKER_HOSTS="${VC_WORKER_HOSTS:-localhost}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONUNBUFFERED=1
# Keep user-provided torch_npu flags, but do not hardcode an unverified capability.
export TORCH_NPU_LEGACY_IMPL_LIST="${TORCH_NPU_LEGACY_IMPL_LIST:-randomness}"
# Optional host libraries required on some platform images only.
for d in /usr/host-lib64 /usr/host-lib; do
  if [[ -d "$d" ]]; then export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:$d"; fi
done

# This standalone adapter uses the user-provided native npu_dynamic_quant codec.
# It deliberately does NOT use the hif8_muon_dropin runtime or its EasyASC kernels.
# Removing stale runtime settings prevents confusion with a PanGu run.
unset HIF8_MUON_CONFIG HIF8_MUON_TARGET HIF8_MUON_BUILD_DIR || true
unset HIF8_MUON_STATE HIF8_MUON_GROUP_SIZE HIF8_MUON_COMPANDING \
      HIF8_MUON_COMPANDING_GAMMA HIF8_MUON_WARMUP_STEPS || true

# MODE="${MODE:-smoke}"                 # 'smoke' = synthetic, 'baseline' = official FineWeb
MODE="${MODE:-baseline}"          # 正式 162M 模型 + FineWeb
STATE="${STATE:-fp32}"            # 原始 FP32 Muon   fp32 or hif8
COMPANDING="${COMPANDING:-0}"     # 不使用 Companding
GAMMA="${GAMMA:-3.0}"             # FP32 模式下不起作用
GROUP_SIZE="${GROUP_SIZE:-128}"   # FP32 模式下不起作用
WARMUP_STEPS="${WARMUP_STEPS:-0}"

SEED="${SEED:-1234}"
MASTER_PORT="${MASTER_PORT:-6003}"
# RUN_NAME="${RUN_NAME:-${MODE}_${STATE}_g${GROUP_SIZE}_c${COMPANDING}_seed${SEED}_$(date +%Y%m%d_%H%M%S)}"
RUN_NAME="${RUN_NAME:-fp32_g128_baseline_1106}"
OUT="${OUT:-/temp/f84454966/nanogpt_runtime/${RUN_NAME}}"
LOG_FILE="logs/${RUN_NAME}.log"



# # ==========================================
# # Checkpoint 保存到独立的大容量磁盘
# # ==========================================
# CKPT_ROOT="/temp/f84454966/nanogpt_checkpoints"
# # 创建目录
# mkdir -p "$CKPT_ROOT/$RUN_NAME"
# mkdir -p "$OUT"
# # 创建软链接：logs 中的 checkpoints 实际指向 /temp
# if [[ ! -e "$OUT/checkpoints" && ! -L "$OUT/checkpoints" ]]; then
#     ln -s "$CKPT_ROOT/$RUN_NAME" "$OUT/checkpoints"
# fi
# echo "[CKPT] Save directory: $CKPT_ROOT/$RUN_NAME"


# 仅创建内部运行目录，不创建 Checkpoint 目录
mkdir -p "$OUT"


if [[ "$MODE" == "baseline" ]]; then
   shopt -s nullglob
   train_shards=(data/fineweb10B/fineweb_train_*.bin)
   val_shards=(data/fineweb10B/fineweb_val_*.bin)
   shopt -u nullglob
   if (( ${#train_shards[@]} == 0 || ${#val_shards[@]} == 0 )); then
      echo '[ERROR] Official FineWeb10B GPT-2 .bin files are missing.' >&2
      echo 'Expected data/fineweb10B/fineweb_train_*.bin and fineweb_val_*.bin' >&2
      echo 'Transfer these files from a network-connected machine. See README_NPU_CN.md.' >&2
      exit 2
   fi
fi

ARGS=(
  --device npu
  --mode "$MODE"
  --state "$STATE"
  --group-size "$GROUP_SIZE"
  --gamma "$GAMMA"
  --warmup-steps "$WARMUP_STEPS"
  --seed "$SEED"
  --out "$OUT"
)
if [[ "$COMPANDING" == 1 ]]; then ARGS+=(--companding); fi
if [[ -n "${TRAIN_STEPS:-}" ]]; then ARGS+=(--train-steps "$TRAIN_STEPS"); fi
export MICRO_BATCH_SIZE=16
if [[ -n "${MICRO_BATCH_SIZE:-}" ]]; then ARGS+=(--micro-batch-size "$MICRO_BATCH_SIZE"); fi
if [[ -n "${VAL_EVERY:-}" ]]; then ARGS+=(--val-every "$VAL_EVERY"); fi
if [[ -n "${LOG_EVERY:-}" ]]; then ARGS+=(--log-every "$LOG_EVERY"); fi
if [[ "${PROFILE_OPTIM:-0}" == 1 ]]; then ARGS+=(--profile-optim); fi



unset QUANT_DIAG_EVERY
# export SAVE_AT=375
export STOP_AFTER_SAVE=0
unset SAVE_AT
unset RESUME_FROM
if [[ -n "${SAVE_AT:-}" ]]; then ARGS+=(--save-at "$SAVE_AT"); fi
if [[ "${STOP_AFTER_SAVE:-0}" == 1 ]]; then ARGS+=(--stop-after-save); fi
if [[ -n "${RESUME_FROM:-}" ]]; then ARGS+=(--resume-from "$RESUME_FROM"); fi





# Optional explicit command-line flags for custom debug experiments.
ARGS+=("$@")
# =========================================================
# Save experiment configuration for reproducibility
# =========================================================

{
    echo "=================================================="
    echo "EXPERIMENT CONFIGURATION"
    echo "=================================================="
    echo "DATE=$(date -Is)"
    echo "WORKDIR=$(pwd)"

    for key in \
        RUN_NAME MODE STATE COMPANDING GAMMA \
        GROUP_SIZE WARMUP_STEPS SEED \
        MICRO_BATCH_SIZE TRAIN_STEPS \
        VAL_EVERY LOG_EVERY PROFILE_OPTIM QUANT_DIAG_EVERY \
        SAVE_AT STOP_AFTER_SAVE RESUME_FROM \
        GPUS_PER_NODE ASCEND_RT_VISIBLE_DEVICES \
        MASTER_PORT HCCL_NPU_SOCKET_PORT_RANGE \
        HCCL_HOST_SOCKET_PORT_RANGE \
        OUT CKPT_ROOT
    do
        printf '%s=%q\n' "$key" "${!key-<unset>}"
    done

    echo "--------------------------------------------------"
    printf 'PYTHON_ARGS='
    printf '%q ' "${ARGS[@]}"
    printf '\n'
    echo "=================================================="

} > "$OUT/run_config.txt"

# 保存启动脚本的完整副本
cp "${BASH_SOURCE[0]}" "$OUT/launch_script_snapshot.sh"






export NANOGPT_LOG_FILE="$(pwd)/$LOG_FILE"
# 每次启动时清空旧日志，重新写入
: > "$NANOGPT_LOG_FILE"

echo "[LAUNCH] mode=$MODE state=$STATE companding=$COMPANDING gamma=$GAMMA world=$GPUS_PER_NODE visible=$ASCEND_RT_VISIBLE_DEVICES"
echo "[LAUNCH] run=$RUN_NAME out=$OUT logfile=$LOG_FILE"
# Host logs and exit status are preserved. PIPESTATUS requires Bash.
set +e
python -m torch.distributed.run --nnodes=1 \
  --nproc_per_node="$GPUS_PER_NODE" --master_addr=127.0.0.1 --master_port="$MASTER_PORT" \
  records/track_3_optimization/train_gpt_npu.py "${ARGS[@]}" \
  2>&1
rc=$?
set -e
exit "$rc"
