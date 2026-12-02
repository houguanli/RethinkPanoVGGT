"""Install the Python wheel bundled with the active CANN; never replace CANN/torch."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

from .build import cann_root


def install(cann_path=None, wheel=None):
    root = cann_root(cann_path)
    choices = [Path(wheel).expanduser().resolve()] if wheel else sorted(
        (root / "python/site-packages").glob("cann_ops_nn-*.whl"))
    if len(choices) != 1 or not choices[0].is_file():
        raise RuntimeError("Expected one bundled cann_ops_nn wheel under {}/python/site-packages; "
                           "install matching CANN ops first, or supply --wheel explicitly".format(root))
    library = root / "lib64/libopapi_nn.so"
    if not library.is_file():
        raise RuntimeError("Matching native NN library missing: " + str(library))
    symbols = subprocess.check_output(["nm", "-D", "--defined-only", str(library)], text=True)
    if not all(re.search(r"\b" + name + r"$", symbols, re.MULTILINE)
               for name in ("aclnnFusedMatmulV2", "aclnnFusedMatmulV2GetWorkspaceSize")):
        raise RuntimeError("The active native NN library has no scale-add V2 API; a Python wheel alone is insufficient. "
                           "Use a matching CANN/ops-nn stack. No CANN or torch packages were changed.")
    selected = choices[0]
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", str(selected)], check=True)
    return {"wheel": str(selected), "wheel_sha256": hashlib.sha256(selected.read_bytes()).hexdigest(),
            "native_library": str(library.resolve()),
            "native_library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
            "V2_symbols_present": True, "npu_executed": False,
            "scope": "installation/static symbols only; run ns-check for actual scaling and precision"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cann-path")
    parser.add_argument("--wheel")
    args = parser.parse_args()
    print(json.dumps(install(args.cann_path, args.wheel), indent=2))


if __name__ == "__main__":
    main()
