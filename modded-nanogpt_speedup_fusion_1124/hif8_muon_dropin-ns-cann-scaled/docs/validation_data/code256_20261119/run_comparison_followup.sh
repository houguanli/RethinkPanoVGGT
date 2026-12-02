#!/usr/bin/env bash
source /data/g84409744/cann_ops_nn_install_20261104/env920.sh
set -u
task_python=/data/g84409744/hif8_gamma3_fused_20261117/venv/bin/python
task_root=/data/g84409744/code256_momentum_20261119
run_case() {
    task_group=$1
    task_suffix=$2
    task_steps=$3
    task_first=$4
    shift 4
    for task_attempt in $(seq "$task_first" $((task_first+2))); do
        task_output="$task_root/full_m224_g${task_group}_${task_suffix}_card6_a${task_attempt}"
        "$task_python" "$task_root/source/code256_momentum_check.py" \
            --physical-card 6 --build "$task_root/build_v1" \
            --split-build /data/g84409744/master_stages_20261118.ueGtks/gamma3_1118/build_v2 \
            --split-source /data/g84409744/master_stages_20261118.ueGtks/gamma3_1118/gamma3_code256.py \
            --legacy-build /data/g84409744/hif8_gamma3_fused_20261117/build_cann_v3 \
            --legacy-source /data/g84409744/hif8_gamma3_fused_20261117/hif8_muon_dropin/experimental/gamma3_runtime.py \
            --legacy-helper /data/g84409744/hif8_gamma3_fused_20261117/origin_code/companding_accel.py \
            --output "$task_output" --groups "$task_group" --steps "$task_steps" \
            --samples 31 --warmup 10 --rounds 3 --numels "$@" > "$task_output.log" 2>&1
        task_status=$?
        tail -n 12 "$task_output.log"
        if [ "$task_status" -eq 0 ]; then
            return 0
        fi
        "$task_python" -c 'import json,sys; r=json.load(open(sys.argv[1])); e=r.get("error", ""); sys.exit(0 if r.get("interference_detected") or "no idle window" in e else 1)' "$task_output/result.json" || return 2
    done
    return 1
}
run_case 128 precision500 500 1
task_status_128=$?
run_case 128 timing 0 1 65536 1048576 62914560
task_status_timing=$?
printf 'CODE256_FOLLOWUP_STATUS precision128=%s timing128=%s\n' "$task_status_128" "$task_status_timing"
test "$task_status_128" -eq 0 && test "$task_status_timing" -eq 0
