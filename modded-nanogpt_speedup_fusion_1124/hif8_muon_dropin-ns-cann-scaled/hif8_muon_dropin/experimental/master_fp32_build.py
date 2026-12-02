"""Build an isolated FP32 update control with the same queued launch bridge."""

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=("a5", "a5pr"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch
    import torch_npu
    import hif8_muon_dropin
    from ..build import cann_root, identity
    from ..queued_launch import add_queue_bindings

    directory = args.output.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "fp32_control_build.json").exists():
        parser.error("use a new build directory")
    package = Path(hif8_muon_dropin.__file__).resolve().parent
    sys.path.insert(0, str(package / "_vendor"))
    os.environ["_HIF8_MUON_COMPILE_TARGET"] = args.target
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    os.environ.setdefault("MAX_JOBS", "2")
    api = __import__("easyasc." + args.target, fromlist=["DirectLaunchManager", "OpExec"])
    import easyasc.directlaunch as directlaunch
    from .master_fp32_kernel import fp32_master_update_stats

    queue = inspect.getsource(add_queue_bindings)
    whitelist = '{"momentum_easyasc_producer", "momentum_easyasc_fp32_producer"}'
    if queue.count(whitelist) != 1:
        raise RuntimeError("queued bridge template changed")
    namespace = {}
    exec(queue.replace(whitelist, repr({"fp32_master_update_stats"})), namespace)
    emitter = api.DirectLaunchManager._plugin_source
    api.DirectLaunchManager._plugin_source = staticmethod(
        lambda descriptors: namespace["add_queue_bindings"](emitter(descriptors), descriptors))
    directlaunch.MODULE_NAME = "hif8_master_fp32_control_" + args.target
    manager = api.DirectLaunchManager(out_dir=str(directory), cann_path=str(cann_root()))
    manager.update = api.OpExec(fp32_master_update_stats)
    weight = torch.empty((1, 8193), dtype=torch.float32)
    update = torch.empty_like(weight, dtype=torch.bfloat16)
    statistics = torch.empty((2, 8), dtype=torch.float32)
    manager.update(weight, update, weight, statistics, weight.numel(), 2, .998, -.01,
                   shape_bindings={0: [-1, 0], 1: [-1, 0], 2: [-1, 0], 3: [1, -1]})
    manager.compile()
    libraries = list(directory.glob(directlaunch.MODULE_NAME + "*.so"))
    if len(libraries) != 1:
        raise RuntimeError("expected exactly one control library")
    sources = [Path(__file__), Path(__file__).with_name("master_fp32_kernel.py"), package / "queued_launch.py"]
    record = {"identity": identity(target=args.target), "library": libraries[0].name,
              "library_sha256": hashlib.sha256(libraries[0].read_bytes()).hexdigest(),
              "source_sha256": {str(path.relative_to(package)): hashlib.sha256(path.read_bytes()).hexdigest()
                                for path in sources},
              "scope": "FP32 update/amax control build only; no NPU acceptance"}
    (directory / "fp32_control_build.json").write_text(json.dumps(record, indent=2) + "\n")
    print("FP32_MASTER_CONTROL_BUILT_NOT_VALIDATED", directory, flush=True)


if __name__ == "__main__":
    main()
