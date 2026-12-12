#!/usr/bin/env bash
# Run the whole task 2.4 pipeline, one step after the other (each step uses all CPU cores).
# Total on a Ryzen 7 7700X (CPU only): ~10-11 hours. Logs go to results/log_<step>.txt.
# Resumable: a finished step leaves results/.done_<step> and is skipped on the next run.
# A step interrupted midway is re-run from its start (delete its partial CSV first).
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_DISABLE_SYMLINKS_WARNING=1 PYTHONWARNINGS=ignore

step() {  # step <name> <command...>
    local name="$1"; shift
    if [ -f "results/.done_$name" ]; then echo "=== skip $name (done)"; return; fi
    echo "=== $(date +%H:%M) $name: $*"
    uv run "$@" 2>&1 | grep --line-buffered -v -i "warn\|Loading weights" > "results/log_$name.txt"
    touch "results/.done_$name"
}

[ -f data/test_224.npy ] || step prepare_data prepare_data.py
step reference reference.py
step quantization quantization.py
step pruning pruning.py
step teacher_logits teacher_logits.py swin_b
step layer_drop layer_drop.py
step distillation distill.py mnv3l_kd mnv3l_ce mnv3s_kd
step distill_bf16 distill_bf16.py
step plots plots.py
echo "=== $(date +%H:%M) done"
