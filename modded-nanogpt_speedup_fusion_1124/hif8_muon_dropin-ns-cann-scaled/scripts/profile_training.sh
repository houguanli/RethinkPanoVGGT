#!/usr/bin/env bash
# Diagnostic timeline only. Run under the original training Python/CANN environment.
set -euo pipefail
if [[ $# -lt 3 || "$1" != "--output" ]]; then
  echo "Usage: bash scripts/profile_training.sh --output NEW_DIR -- ORIGINAL_TRAIN_COMMAND [ARGS...]" >&2
  exit 2
fi
muon_trace_output="$2"
shift 2
[[ "${1:-}" == "--" ]] && shift
[[ $# -gt 0 ]] || { echo "Missing original training command" >&2; exit 2; }
command -v msprof >/dev/null || { echo "Source this machine's CANN set_env.sh; msprof is unavailable." >&2; exit 2; }
[[ ! -e "$muon_trace_output" ]] || { echo "Use a new output directory; existing traces are preserved." >&2; exit 2; }
mkdir -p "$muon_trace_output"
cat > "$muon_trace_output/DIAGNOSTIC_SCOPE.txt" <<'SCOPE'
Full application timeline: backward/gradient reduction, both Muon instances,
AllToAll, NS and state writes. This run is for scheduling diagnosis, not latency
acceptance. Check steady-state iterations and actual device task timestamps.
AI Core PMU sampling is disabled in this first pass; kernel/HCCL task and runtime
API timestamps are enabled. The training command/config/working directory stay
owned by the caller. No optimizer backend or precision setting is changed.
SCOPE
exec msprof --output="$muon_trace_output" --task-time=l1 --hccl=on \
  --runtime-api=on --ascendcl=on --ai-core=off "$@"
