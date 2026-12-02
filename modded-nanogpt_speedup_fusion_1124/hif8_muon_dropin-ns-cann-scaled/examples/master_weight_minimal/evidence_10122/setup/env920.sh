# Source only in the diagnostic shell; never add to a global profile.
_diag_sdk='/data/g84409744/hif8_master_diagnosis_10122/sdk920'
_diag_filter_path() {
    local item result=""
    local -a items
    IFS=: read -r -a items <<< "$1"
    for item in "${items[@]}"; do
        case "$item" in /usr/local/Ascend/cann*|/usr/local/Ascend/ascend-toolkit*) continue ;; esac
        [ -z "$item" ] || result="${result:+$result:}$item"
    done
    printf '%s' "$result"
}
export LD_LIBRARY_PATH="$_diag_sdk/lib64:$_diag_sdk/lib64/plugin/opskernel:$(_diag_filter_path "${LD_LIBRARY_PATH:-}")"
export PYTHONPATH="$_diag_sdk/python/site-packages:$_diag_sdk/opp/built-in/op_impl/ai_core/tbe:$(_diag_filter_path "${PYTHONPATH:-}")"
export PATH="$_diag_sdk/bin:$_diag_sdk/compiler/ccec_compiler/bin:$(_diag_filter_path "$PATH")"
export ASCEND_HOME_PATH="$_diag_sdk"
export ASCEND_TOOLKIT_HOME="$_diag_sdk"
export ASCEND_OPP_PATH="$_diag_sdk/opp"
export ASCEND_AICPU_PATH="$_diag_sdk"
export TORCH_EXTENSIONS_DIR='/data/g84409744/hif8_master_diagnosis_10122/torch_extensions_920'
unset ASCEND_CUSTOM_OPP_PATH
unset -f _diag_filter_path
unset _diag_sdk
