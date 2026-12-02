"""Assemble a process-local official SDK by pure extraction, never installation.

No driver, /usr/local, user profile, install registry or numerical test is touched.
Run after downloading and hash-verifying the two pinned official .run files.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-root", type=Path, required=True)
    args = parser.parse_args()
    work = args.work_root.resolve()
    sdk = work / "sdk920"
    sdk.mkdir(exist_ok=True)
    sources = {}
    for filename, expected in {
        "Ascend-cann-toolkit_9.2.0_linux-x86_64.run.part": "392abfe9d605b40ad1a4855e66f01eae5be6c3a898e27af086b737634371e775",
        "Ascend-cann-950-ops_9.2.0_linux-x86_64.run.part": "ef288ad94c15c54e5a6647197cf745ffd75f686b62ec0b8b678a8e03bd5834bf",
    }.items():
        path = work / "sdk_downloads" / filename
        digest = hashlib.file_digest(path.open("rb"), "sha256").hexdigest()
        if digest != expected:
            raise RuntimeError("download hash mismatch: " + filename)
        sources[str(path)] = digest
    choices = {
        "toolkit": ["cann-npu-runtime", "cann-opbase", "cann-metadef", "cann-ge-executor", "cann-ge-compiler",
                    "cann-asc-devkit", "cann-bisheng-compiler", "cann-acl-extend", "cann-ncs", "cann-hcomm",
                    "cann-oam-tools", "cann-asc-tools", "cann-graph-autofusion", "cann-tbe-tik"],
        "ops": ["cann-950-ops-nn", "cann-950-ops-math", "cann-950-ops-legacy", "cann-hccl"],
    }
    for group, prefixes in choices.items():
        for prefix in prefixes:
            matches = list((work / "sdk_extract" / group / "run_package").glob(prefix + "_9.2.0_*.run"))
            if len(matches) != 1:
                raise RuntimeError("expected one inner package: " + prefix)
            package = matches[0]
            payload = work / "sdk_payloads" / prefix
            marker = work / "sdk_payloads" / (prefix + ".extracted")
            if not marker.exists():
                print("PURE_EXTRACT", prefix, flush=True)
                subprocess.run(["bash", str(package), "--noexec", "--extract=" + str(payload)], check=True)
                marker.touch()
            # Only the new, private tree is the destination. Shared files in
            # installer scripts may overlap, but no installer script is run.
            # Some shared vendor files are read-only. Replacing the destination
            # inode avoids changing their modes and never follows an old link.
            subprocess.run(["cp", "-a", "--remove-destination", str(payload) + "/.", str(sdk)], check=True)
    for name in ("lib64", "include", "bin", "compiler", "tools"):
        target = sdk / "x86_64-linux" / name
        link = sdk / name
        if target.exists() and not link.exists():
            link.symlink_to(Path("x86_64-linux") / name, target_is_directory=True)
    env = f'''# Source only in the diagnostic shell; never add to a global profile.
_diag_sdk={str(sdk)!r}
_diag_filter_path() {{
    local item result=""
    local -a items
    IFS=: read -r -a items <<< "$1"
    for item in "${{items[@]}}"; do
        case "$item" in /usr/local/Ascend/cann*|/usr/local/Ascend/ascend-toolkit*) continue ;; esac
        [ -z "$item" ] || result="${{result:+$result:}}$item"
    done
    printf '%s' "$result"
}}
export LD_LIBRARY_PATH="$_diag_sdk/lib64:$_diag_sdk/lib64/plugin/opskernel:$(_diag_filter_path "${{LD_LIBRARY_PATH:-}}")"
export PYTHONPATH="$_diag_sdk/python/site-packages:$_diag_sdk/opp/built-in/op_impl/ai_core/tbe:$(_diag_filter_path "${{PYTHONPATH:-}}")"
export PATH="$_diag_sdk/bin:$_diag_sdk/compiler/ccec_compiler/bin:$(_diag_filter_path "$PATH")"
export ASCEND_HOME_PATH="$_diag_sdk"
export ASCEND_TOOLKIT_HOME="$_diag_sdk"
export ASCEND_OPP_PATH="$_diag_sdk/opp"
export ASCEND_AICPU_PATH="$_diag_sdk"
export TORCH_EXTENSIONS_DIR={str(work / "torch_extensions_920")!r}
unset ASCEND_CUSTOM_OPP_PATH
unset -f _diag_filter_path
unset _diag_sdk
'''
    (work / "env920.sh").write_text(env)
    receipt = {"scope": "Pure official-payload extraction and private path setup; not NPU acceptance",
               "sources_sha256": sources, "sdk": str(sdk), "packages": choices,
               "env_sha256": hashlib.sha256(env.encode()).hexdigest()}
    (work / "sdk920_preparation.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("PRIVATE_SDK_PREPARED", sdk, flush=True)


if __name__ == "__main__":
    main()
