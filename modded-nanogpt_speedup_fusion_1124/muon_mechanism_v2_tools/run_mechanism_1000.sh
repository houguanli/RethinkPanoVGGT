#!/usr/bin/env bash
# Launch from Step 0 using project's own launch_nanoGPT.sh and NPU selection.
# Keeps 3250-step LR schedule while stopping at Step 1000.
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
unset TRAIN_STEPS RESUME_FROM SAVE_AT
export MODE=baseline
export STATE=fp32
export COMPANDING=0
export GROUP_SIZE=128
export WARMUP_STEPS=0
export SEED=1234
export MICRO_BATCH_SIZE=16
export LOG_EVERY=1
export MUON_MECH_DIAG_EVERY=10
export MUON_MECH_MAX_MATS=0
export MUON_MECH_GAMMA=3.0
export MUON_MECH_STOP_AT=1000
export MUON_MECH_FINAL_VAL=1
export RUN_NAME="${RUN_NAME:-fp32_mechanism_step0_1000_g128_gamma3}"
export MASTER_PORT="${MASTER_PORT:-6015}"
export PYTHONDONTWRITEBYTECODE=1
exec bash launch_nanoGPT.sh
