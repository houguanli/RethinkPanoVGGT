#!/usr/bin/env bash
# Run from the nanoGPT project root. Defaults: FOUR complete 3250-step runs.
# Only PanGu-style .log files are retained in this project's logs/ directory.
# Usage: bash run_nano_fusion_ab.sh [fp32|fp32_fused|hif8_native|hif8_fused ...]
# Optional short check: STOP_AT=100 bash run_nano_fusion_ab.sh
set -Eeuo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"
FUSION_ROOT="${FUSION_ROOT:-$PROJECT_ROOT/hif8_muon_dropin-ns-cann-scaled}"
PYTHON_BIN="${NANOGPT_PYTHON:-python}"
LOG_ROOT="$PROJECT_ROOT/logs"
TEMP_ROOT="${NANOGPT_TEMP_ROOT:-/temp/f84454966/nanogpt_runtime}"
DATA_ROOT="${DATA_ROOT:-$(dirname "$PROJECT_ROOT")/data/fineweb10B}"
export TRAIN_GLOB="${TRAIN_GLOB:-$DATA_ROOT/fineweb_train_*.bin}"
export VAL_GLOB="${VAL_GLOB:-$DATA_ROOT/fineweb_val_*.bin}"
export STOP_AT="${STOP_AT:-0}"

variants=("$@")
if [[ ${#variants[@]} -eq 0 ]]; then
    variants=(hif8_fused hif8_native fp32 fp32_fused)
fi
need_build=0
for config in "${variants[@]}"; do
    case "$config" in
        fp32|hif8_native) ;;
        fp32_fused|hif8_fused) need_build=1 ;;
        *) echo "Unknown configuration: $config" >&2; exit 2 ;;
    esac
done
[[ -f "$FUSION_ROOT/nano_gpt/train_gpt_npu.py" ]] || {
    echo "Fusion source missing: $FUSION_ROOT/nano_gpt/train_gpt_npu.py" >&2
    echo "Place this script in the nanoGPT project root beside the unpacked fusion package." >&2
    exit 2
}
FUSION_ROOT="$(cd "$FUSION_ROOT" && pwd)"

# Match the environment used by the existing project launcher.
if [[ -f /usr/local/Ascend/cann/set_env.sh ]]; then
    set +u
    source /usr/local/Ascend/cann/set_env.sh
    set -u
fi
export PYTHONPATH="$FUSION_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export ASCEND_LAUNCH_BLOCKING="${ASCEND_LAUNCH_BLOCKING:-0}"
export VC_WORKER_HOSTS="${VC_WORKER_HOSTS:-localhost}"
export TORCH_NPU_LEGACY_IMPL_LIST="${TORCH_NPU_LEGACY_IMPL_LIST:-randomness}"
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-auto}"
export HCCL_HOST_SOCKET_PORT_RANGE="${HCCL_HOST_SOCKET_PORT_RANGE:-auto}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3}"
export NANOGPT_NPROC_PER_NODE="${NANOGPT_NPROC_PER_NODE:-4}"
export MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-16}"
export SEED="${SEED:-1234}"
export MUON_MECH_DIAG_EVERY=0
export MUON_MECH_STOP_AT="$STOP_AT"
export MUON_MECH_FINAL_VAL=1
unset MUON_COMPANDING_IMPL NANOGPT_LOG_FILE
unset HIF8_MUON_CONFIG HIF8_MUON_TARGET HIF8_MUON_BUILD_DIR
unset HIF8_MUON_STATE HIF8_MUON_GROUP_SIZE HIF8_MUON_COMPANDING
unset HIF8_MUON_COMPANDING_GAMMA HIF8_MUON_WARMUP_STEPS

for directory in /usr/host-lib64 /usr/host-lib; do
    if [[ -d "$directory" ]]; then
        export LD_LIBRARY_PATH="$directory${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
done

# Check paths before reserving four NPU workers. No NPU is initialized here.
"$PYTHON_BIN" - "$FUSION_ROOT" <<'PY'
import glob
import importlib.util
import os
from pathlib import Path
import sys

spec = importlib.util.find_spec("nano_gpt")
expected = Path(sys.argv[1], "nano_gpt", "__init__.py").resolve()
if spec is None or spec.origin is None or Path(spec.origin).resolve() != expected:
    raise SystemExit("nano_gpt import resolved to the wrong package")
for name in ("TRAIN_GLOB", "VAL_GLOB"):
    files = glob.glob(os.environ[name])
    print(f"[DATA] {name}={os.environ[name]} files={len(files)}", flush=True)
    if not files:
        raise SystemExit(f"No files match {name}; set DATA_ROOT or {name} to the existing FineWeb data")
for name in ("STOP_AT", "NANOGPT_NPROC_PER_NODE", "MICRO_BATCH_SIZE", "SEED"):
    try:
        value = int(os.environ[name])
    except ValueError:
        raise SystemExit(f"{name} must be an integer")
    if name in ("NANOGPT_NPROC_PER_NODE", "MICRO_BATCH_SIZE") and value <= 0:
        raise SystemExit(f"{name} must be positive")
    if name == "STOP_AT" and not 0 <= value <= 3250:
        raise SystemExit("STOP_AT must be 0 (full training) or 1..3250")
print(f"[SOURCE] {expected.parent}", flush=True)
PY

if [[ "$need_build" == 1 ]]; then
    # Prefer an explicit NANO_BUILD; otherwise find a matching existing nanoGPT
    # build. A PanGu build cannot pass this manifest/source/library check.
    NANO_BUILD="$("$PYTHON_BIN" - "$PROJECT_ROOT" "$FUSION_ROOT" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import sys

project, source = map(Path, sys.argv[1:])
kernel_root = source / "hif8_muon_dropin" / "experimental"
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
expected = {name: sha(kernel_root / name) for name in
            ("nanogpt_momentum.py", "nanogpt_momentum_kernels.py")}
explicit = os.environ.get("NANO_BUILD", "")
if explicit:
    candidates = [Path(explicit).expanduser()]
else:
    candidates = []
    for root in (project, source):
        candidates.extend(root.glob("build_nanogpt*"))
    temp = Path("/temp/f84454966")
    if temp.is_dir():
        candidates.extend(temp.glob("hif8_nanogpt.*/build_nanogpt*"))
        candidates.extend(temp.glob("build_nanogpt*"))
valid = []
for root in candidates:
    manifest = root / "nanogpt_momentum_build.json"
    try:
        record = json.loads(manifest.read_text())
        library = root / record["library"]
        if record["sources"] != expected or sha(library) != record["library_sha256"]:
            continue
        valid.append((manifest.stat().st_mtime_ns, root.resolve()))
    except (OSError, ValueError, KeyError, TypeError):
        continue
if not valid:
    raise SystemExit("No matching nanoGPT fusion build. Set NANO_BUILD to the matching compiled directory; "
                     "if source/Python/CANN changed, rebuild on the training machine.")
print(max(valid, key=lambda item: item[0])[1])
PY
)"
    export NANO_BUILD
else
    NANO_BUILD="${NANO_BUILD:-}"
fi

mkdir -p "$LOG_ROOT" "$TEMP_ROOT"
scratch="$(mktemp -d "$TEMP_ROOT/nano_ab_tmp.XXXXXX")"
CURRENT_LOG=""
cleanup() {
    status=$?
    trap - EXIT
    if [[ "$status" != 0 ]]; then
        echo "[FAILED] exit=$status; subsequent configurations were not started." >&2
        if [[ -n "$CURRENT_LOG" && -f "$CURRENT_LOG" ]]; then
            printf '[%s] run failed | exit code: %s |\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$status" >> "$CURRENT_LOG"
        fi
    fi
    # This mktemp-created directory contains only this invocation's disposable
    # settings/metrics/runtime files. No checkpoints are requested.
    rm -rf -- "$scratch"
    exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

tag="$(date +%Y%m%d_%H%M%S)_$$"
echo "[PROJECT] $PROJECT_ROOT"
echo "[CONFIGURATIONS] ${variants[*]}"
echo "[TRAINING] schedule=3250 stop_at=$STOP_AT workers=$NANOGPT_NPROC_PER_NODE micro_batch=$MICRO_BATCH_SIZE seed=$SEED"
echo "[BUILD] ${NANO_BUILD:-not needed}"
echo "[LOG_DIRECTORY] $LOG_ROOT"

for config in "${variants[@]}"; do
    out="$scratch/$config"
    mkdir -p "$out"
    CURRENT_LOG="$LOG_ROOT/nano_fusion_${tag}_${config}.log"
    # Refuse accidental overwrites even if an unexpected filename collision occurs.
    (set -o noclobber; : > "$CURRENT_LOG")
    export NANOGPT_LOG_FILE="$CURRENT_LOG"
    printf '[%s] launch | config: %s | schedule steps: 3250 | stop at: %s | world size: %s | micro batch: %s | seed: %s |\n' \
        "$(date '+%Y-%m-%d %H:%M:%S')" "$config" "$STOP_AT" "$NANOGPT_NPROC_PER_NODE" "$MICRO_BATCH_SIZE" "$SEED" >> "$CURRENT_LOG"
    echo "[RUN] config=$config"
    echo "[LOG] $CURRENT_LOG"

    "$PYTHON_BIN" -m torch.distributed.run \
        --standalone --nproc_per_node="$NANOGPT_NPROC_PER_NODE" \
        -m nano_gpt.train_gpt_npu \
        --config "$FUSION_ROOT/nano_gpt/configs/${config}.json" \
        --fused-build-dir "$NANO_BUILD" \
        --mode baseline --device npu --train-steps 3250 \
        --train-glob "$TRAIN_GLOB" --val-glob "$VAL_GLOB" \
        --micro-batch-size "$MICRO_BATCH_SIZE" --seed "$SEED" \
        --group-size 128 --gamma 3.0 --muon-m 15 --warmup-steps 0 \
        --companding-impl code256_int32 --fused-fallback error \
        --log-every 1 --quant-diag-every 0 --attention-backend auto \
        --out "$out"

    # Persist actual path checks as PanGu-style lines in the SAME log before
    # deleting temporary runtime JSONs. Each owner rank must use its backend.
    "$PYTHON_BIN" - "$out" "$config" "$CURRENT_LOG" <<'PY'
from datetime import datetime
import json
import os
from pathlib import Path
import re
import sys

out, config, logfile = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
workers = int(os.environ["NANOGPT_NPROC_PER_NODE"])
stop = int(os.environ["STOP_AT"])
expected_steps = stop or 3250
backend = "fused" if config.endswith("_fused") else "native"
state = "hif8" if config.startswith("hif8") else "fp32"
reports = sorted(out.glob("muon_runtime_rank*.json"))
if len(reports) != workers:
    raise SystemExit(f"Expected {workers} runtime reports, got {len(reports)}")
for path in reports:
    r = json.loads(path.read_text())
    calls = r.get("counts", {}).get(f"{backend}.{state}", 0)
    fallbacks = r.get("fallback_reasons", {})
    valid = (r.get("backend") == backend and r.get("state_mode") == state
             and r.get("completed_steps") == expected_steps and calls > 0 and not fallbacks)
    line = (f"[{datetime.now():%Y-%m-%d %H:%M:%S}] runtime check | config: {config} | "
            f"rank: {r.get('rank')} | backend: {r.get('backend')} | calls: {calls} | "
            f"completed steps: {r.get('completed_steps')} | fallbacks: {json.dumps(fallbacks)} | "
            f"passed: {int(valid)} |")
    print(line, flush=True)
    with logfile.open("a") as f:
        f.write(line + "\n")
    if not valid:
        raise SystemExit("Runtime path check failed")
text = logfile.read_text()
training = re.findall(r"\biteration\s+(\d+)\s*/[^\n]*elapsed time per iteration\s*\(ms\)", text)
if len(set(map(int, training))) != expected_steps:
    raise SystemExit("PanGu log is missing training step records; refusing to label this run complete")
with logfile.open("a") as f:
    f.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] run completed | config: {config} | "
            f"completed steps: {expected_steps} |\n")
PY
    echo "[FINISHED] $config"
done
CURRENT_LOG=""
echo "[ALL_DONE] ${#variants[@]} run(s) completed. Logs: $LOG_ROOT/nano_fusion_${tag}_*.log"
