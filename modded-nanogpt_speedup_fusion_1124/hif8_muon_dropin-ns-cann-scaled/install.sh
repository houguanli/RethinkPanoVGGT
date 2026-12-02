#!/usr/bin/env bash
set -eo pipefail

hif8_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
hif8_python="${MUON_PYTHON:-python3}"
hif8_skip_build=0
hif8_optimizer=""
hif8_cann=""
hif8_build=""
hif8_allow_drift=0
hif8_target=""
hif8_rebuild=0
hif8_install_cann_nn=0
hif8_master=0
hif8_master_only=0
hif8_master_build=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --python) hif8_python="$2"; shift 2 ;;
    --cann-path) hif8_cann="$2"; shift 2 ;;
    --build-dir) hif8_build="$2"; shift 2 ;;
    --optimizer-file) hif8_optimizer="$2"; shift 2 ;;
    --skip-build) hif8_skip_build=1; shift ;;
    --allow-source-drift) hif8_allow_drift=1; shift ;;
    --target) hif8_target="$2"; shift 2 ;;
    --rebuild) hif8_rebuild=1; shift ;;
    --with-cann-ops-nn) hif8_install_cann_nn=1; shift ;;
    --with-master) hif8_master=1; shift ;;
    --master-only) hif8_master=1; hif8_master_only=1; shift ;;
    --master-build-dir) hif8_master_build="$2"; shift 2 ;;
    --help|-h)
      cat <<'HELP'
Usage: bash install.sh [--python PYTHON] [--cann-path CANN] [--build-dir DIR]
                      [--optimizer-file PATH] [--skip-build] [--allow-source-drift]
                      [--target auto|a5|a5pr] [--rebuild]
                      [--with-cann-ops-nn]
                      [--with-master|--master-only] [--master-build-dir DIR]
Installs the Python package into the selected environment, builds on the target
Linux/CANN stack, and optionally backs up and replaces one optimizer file.
It does not install/upgrade torch, torch_npu, CANN or HCCL.
Master codec installation exposes explicit split/merge/update APIs; it does not
enable compressed master storage through the existing momentum/NS JSON.
HELP
      exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done
if [[ "$hif8_master_only" == 1 && -n "$hif8_optimizer" ]]; then
  echo "--master-only exposes explicit APIs; omit --optimizer-file or use --with-master for momentum/NS installation." >&2
  exit 2
fi
if [[ -n "$hif8_optimizer" ]]; then
  hif8_optimizer="$("$hif8_python" -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).expanduser().resolve())' "$hif8_optimizer")"
fi
if [[ -n "$hif8_cann" ]]; then
  [[ -r "$hif8_cann/set_env.sh" ]] || { echo "Missing CANN set_env.sh" >&2; exit 2; }
  set --
  source "$hif8_cann/set_env.sh"
fi
hif8_python="$("$hif8_python" -c 'import sys; print(sys.executable)')"
# Build from outside the checkout so its egg-info cannot shadow installed metadata.
(
  cd "$hif8_root/.."
  "$hif8_python" -m pip install --no-build-isolation "$hif8_root"
)
cd "$hif8_root"
if [[ "$hif8_install_cann_nn" == 1 ]]; then
  "$hif8_python" -m hif8_muon_dropin.install_cann_nn
fi
if [[ "$hif8_skip_build" == 0 && "$hif8_master_only" == 0 ]]; then
  hif8_build_args=()
  [[ -z "$hif8_cann" ]] || hif8_build_args+=(--cann-path "$hif8_cann")
  [[ -z "$hif8_build" ]] || hif8_build_args+=(--build-dir "$hif8_build")
  [[ -z "$hif8_target" ]] || hif8_build_args+=(--target "$hif8_target")
  [[ "$hif8_rebuild" == 0 ]] || hif8_build_args+=(--force)
  "$hif8_python" -m hif8_muon_dropin.build "${hif8_build_args[@]}"
fi
if [[ "$hif8_skip_build" == 0 && "$hif8_master" == 1 ]]; then
  hif8_master_args=()
  [[ -z "$hif8_cann" ]] || hif8_master_args+=(--cann-path "$hif8_cann")
  [[ -z "$hif8_master_build" ]] || hif8_master_args+=(--build-dir "$hif8_master_build")
  [[ -z "$hif8_target" ]] || hif8_master_args+=(--target "$hif8_target")
  [[ "$hif8_rebuild" == 0 ]] || hif8_master_args+=(--force)
  "$hif8_python" -m hif8_muon_dropin.master_build "${hif8_master_args[@]}"
fi
if [[ -n "$hif8_optimizer" ]]; then
  hif8_install_args=(--optimizer-file "$hif8_optimizer")
  [[ "$hif8_allow_drift" == 0 ]] || hif8_install_args+=(--allow-source-drift)
  "$hif8_python" -m hif8_muon_dropin.install "${hif8_install_args[@]}"
fi
if [[ "$hif8_master_only" == 1 ]]; then
  echo "Master codec installed. See docs/MASTER_CODEC_FUSED_CN.md for explicit API usage."
else
  echo "Installed. Start with HIF8_MUON_CONFIG=$hif8_root/configs/baseline.json"
fi
if [[ -n "$hif8_build" ]]; then
  echo "Use the same HIF8_MUON_BUILD_DIR=$hif8_build when starting training."
fi
