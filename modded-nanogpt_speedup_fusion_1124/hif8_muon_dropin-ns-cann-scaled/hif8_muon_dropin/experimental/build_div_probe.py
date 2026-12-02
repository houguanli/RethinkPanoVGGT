"""Compile original and 1ULP/FTZ-disabled division controls; no NPU execution."""

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", choices=["a5", "a5pr"], required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    import torch
    import torch_npu
    import hif8_muon_dropin
    package = Path(hif8_muon_dropin.__file__).resolve().parent
    sys.path.insert(0, str(package / "_vendor"))
    os.environ["_HIF8_MUON_COMPILE_TARGET"] = a.target
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    os.environ.setdefault("MAX_JOBS", "2")
    api = importlib.import_module("easyasc." + a.target)
    import easyasc.directlaunch as directlaunch
    from hif8_muon_dropin.kernels.muon_producer import momentum_easyasc_producer
    from hif8_muon_dropin.kernels.muon_fp32 import momentum_easyasc_fp32_producer
    from hif8_muon_dropin.experimental.producer_1ulp import momentum_easyasc_1ulp_producer
    from hif8_muon_dropin.build import cann_root, identity
    output = Path(a.output).resolve(); output.mkdir(parents=True, exist_ok=True)
    if (output / "probe_build.json").exists(): p.error("use a new output directory")
    directlaunch.MODULE_NAME = "hif8_div_probe_" + a.target
    manager = api.DirectLaunchManager(out_dir=str(output), cann_path=str(cann_root()))
    manager.original = api.OpExec(momentum_easyasc_producer)
    manager.fp32 = api.OpExec(momentum_easyasc_fp32_producer)
    manager.one_ulp = api.OpExec(momentum_easyasc_1ulp_producer)
    rows = 257
    q = torch.empty((rows, 128), dtype=torch.uint8)
    s = torch.empty((1, rows), dtype=torch.float32)
    g = torch.empty((rows, 128), dtype=torch.float32)
    ns = torch.empty_like(g, dtype=torch.bfloat16)
    bindings = {0: [0, -1], 1: [-1, 0], 2: [0, -1], 3: [0, -1], 4: [-1, 0], 5: [0, -1]}
    manager.original(q, s, g, q, s, ns, rows, .95, 15., shape_bindings=bindings)
    manager.one_ulp(q, s, g, q, s, ns, rows, .95, 15., shape_bindings=bindings)
    manager.fp32(g, g, g, ns, rows, .95, shape_bindings={0: [0, -1], 1: [0, -1], 2: [0, -1], 3: [0, -1]})
    manager.compile()
    library = next(output.glob(directlaunch.MODULE_NAME + "*.so"))
    files = [Path(__file__), Path(__file__).with_name("producer_1ulp.py"), package / "kernels/muon_producer.py", package / "kernels/muon_fp32.py"]
    record = {"scope": "SDK build only; no NPU precision/performance acceptance", "identity": identity(target=a.target),
              "library": str(library), "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
              "source_sha256": {str(path.relative_to(package)): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}}
    (output / "probe_build.json").write_text(json.dumps(record, indent=2) + "\n")
    print("DIV_PROBE_BUILD_ONLY", output)


if __name__ == "__main__": main()
