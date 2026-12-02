#!/usr/bin/env bash
# Run from project root; this launcher does not start a second experiment automatically.
set -Eeuo pipefail
variant="${1:-code256_int32}"
case "$variant" in pow|cube_lut|code256_int32) ;; *) echo 'Usage: bash patch/run_companding_ab.sh [pow|cube_lut|code256_int32]' >&2; exit 2;; esac
project_root="${PROJECT_ROOT:-$PWD}"
cd "$project_root"
if [[ ! -f records/track_3_optimization/companding_accel.py ]]; then
  echo 'Apply apply_patch.py from the project root first.' >&2; exit 2
fi
if [[ -f launch_nanoGPT.sh ]]; then launcher=launch_nanoGPT.sh
elif [[ -f launch.sh ]]; then launcher=launch.sh
else echo 'Project launcher missing' >&2; exit 2; fi
unset TRAIN_STEPS RESUME_FROM SAVE_AT
export MODE=baseline STATE=hif8 COMPANDING=1 GAMMA=3.0 GROUP_SIZE=128 WARMUP_STEPS=0
export MUON_COMPANDING_IMPL="$variant"
export LOG_EVERY=1 QUANT_DIAG_EVERY=0 MUON_MECH_DIAG_EVERY=0
export MUON_MECH_STOP_AT="${STOP_AT:-1000}"
export MUON_MECH_FINAL_VAL="${MUON_MECH_FINAL_VAL:-1}"
export SEED="${SEED:-1234}"
export MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-16}"
export PROFILE_OPTIM="${PROFILE_OPTIM:-0}"
export MEMORY_AUDIT=0
export PYTHONDONTWRITEBYTECODE=1
export RUN_NAME="${RUN_NAME:-hif8_g128_gamma3_${variant}_$(date +%Y%m%d_%H%M%S)}"
export MASTER_PORT="${MASTER_PORT:-6015}"
echo "[COMPANDING_AB] impl=$variant step_logs=1 mechanism_diag=0 quant_diag=0 stop_at=$MUON_MECH_STOP_AT profile_optim=$PROFILE_OPTIM"
exec bash "$launcher"
