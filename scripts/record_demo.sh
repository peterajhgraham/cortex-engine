#!/usr/bin/env bash
# Record `make demo` on CPU with the trained Cortex-XS weights and render a GIF.
#
#   make checkpoints && make demo-gif
#
# Needs asciinema (pip install asciinema) and agg
# (cargo install --git https://github.com/asciinema/agg).
set -euo pipefail

cd "$(dirname "$0")/.."
CKPT=${CKPT:-benchmarks/training/cortex_xs_l32l2_tok50_seed0_final.pt}
OUT=${OUT:-docs/figures/demo.gif}
CAST=$(mktemp "${TMPDIR:-/tmp}/demo-cast.XXXXXX")  # portable: BSD mktemp has no --suffix
trap 'rm -f "$CAST"' EXIT

if head -c 40 "$CKPT" | grep -q "git-lfs"; then
    echo "$CKPT is a git-lfs pointer; run 'make checkpoints' first" >&2
    exit 1
fi

# The typed command is echoed so the GIF shows what produced the output.
asciinema rec --overwrite --quiet --cols 100 --rows 26 --idle-time-limit 1.5 \
    --command "bash -c 'printf \"\$ CORTEX_DEVICE=cpu CORTEX_CHECKPOINT=$CKPT make demo\n\"; \
        CORTEX_DEVICE=cpu CORTEX_CHECKPOINT=$CKPT make --no-print-directory demo; sleep 2'" \
    "$CAST"

agg --theme monokai --font-size 14 --fps-cap 10 --last-frame-duration 4 "$CAST" "$OUT"
ls -l "$OUT"
