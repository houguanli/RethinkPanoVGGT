#!/usr/bin/env bash
set -euo pipefail
NANOGPT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
NANOGPT_WORKERS=${NANOGPT_NPROC_PER_NODE:-1}
NANOGPT_INTERPRETER=${NANOGPT_PYTHON:-python}
cd "$NANOGPT_ROOT"
if [[ "$NANOGPT_WORKERS" == 1 ]]; then
    exec "$NANOGPT_INTERPRETER" -m nano_gpt.train_gpt_npu "$@"
fi
exec "$NANOGPT_INTERPRETER" -m torch.distributed.run --standalone \
    --nproc_per_node="$NANOGPT_WORKERS" -m nano_gpt.train_gpt_npu "$@"
