"""Build and load the exact Code256 momentum producer for group128."""

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

GROUP = 128
TARGET_MAX = 224.
KERNEL = "code256_momentum_g128"


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sources():
    this = Path(__file__).resolve()
    return {p.name: _sha(p) for p in (this, this.with_name("code256_producer_kernels.py"))}


class Code256Producer:
    """In-place Code256 q/scale update and BF16 Nesterov output."""

    def __init__(self, build_dir, *, device, table):
        import torch
        from ..build import identity
        from ..hardware import runtime_device

        self.device = torch.device(device)
        if self.device.type != "npu" or self.device.index is None:
            raise ValueError("use the gradient's explicit NPU device")
        if (table.device != self.device or table.dtype != torch.float32 or table.numel() != 256
                or not table.is_contiguous() or table.data_ptr() % 32):
            raise ValueError("use the aligned device-local FP32 Code256 table")
        self.table = table.view(1, -1)
        root = Path(build_dir).resolve()
        record = json.loads((root / "code256_producer_build.json").read_text())
        target = runtime_device(self.device.index)["target"]
        if record["identity"] != identity(target=target) or record["sources"] != _sources():
            raise RuntimeError("Code256 producer source or ABI differs, rebuild on the target stack")
        library = root / record["library"]
        if _sha(library) != record["library_sha256"]:
            raise RuntimeError("Code256 producer library hash differs")
        name = library.name.split(".")[0]
        module = sys.modules.get(name)
        if module is None:
            spec = importlib.util.spec_from_file_location(name, library)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            sys.modules[name] = module
        elif Path(module.__file__).resolve() != library:
            raise RuntimeError("only one build of the Code256 producer may share a process")
        self.record = record
        self.launch = getattr(module, KERNEL + "_queued")

    def supports(self, q, scale, grad):
        import torch

        return (
            q.device == scale.device == grad.device == self.device
            and q.dtype == torch.uint8 and scale.dtype == grad.dtype == torch.float32
            and q.ndim == 2 and q.shape[1] == GROUP and q.numel() > 0
            and q.numel() == grad.numel() and scale.numel() == q.shape[0]
            and all(t.is_contiguous() and t.data_ptr() % 32 == 0 for t in (q, scale, grad))
        )

    @staticmethod
    def _valid_beta(beta):
        return math.isfinite(float(beta))

    def update_(self, q, scale, grad, *, beta):
        if not self.supports(q, scale, grad) or not self._valid_beta(beta):
            raise ValueError("expected aligned group128 q, FP32 scales/gradient and finite beta")
        return self._update_ready(q, scale, grad, beta)

    def maybe_update_(self, q, scale, grad, *, beta):
        """Use the caller's existing path for unsupported layouts."""
        if not self.supports(q, scale, grad) or not self._valid_beta(beta):
            return None
        return self._update_ready(q, scale, grad, beta)

    def _update_ready(self, q, scale, grad, beta):
        import torch

        with torch.no_grad(), torch.npu.device(self.device):
            # Retain the exact Torch FP32 pow used by the original Code256 path.
            roots = scale.view(1, -1).pow(1. / 3.)
            ns = torch.empty_like(grad, dtype=torch.bfloat16)
            stream = torch.npu.current_stream(self.device)
            for tensor in (q, scale, grad, roots, self.table, ns):
                tensor.record_stream(stream)
            qview = q.view(1, -1)
            self.launch(qview, roots, grad.view(1, -1), self.table, qview, scale.view(1, -1),
                        ns.view(1, -1), grad.numel(), q.shape[0], float(beta), TARGET_MAX)
        return ns


def build(target, output):
    import inspect
    import os
    import torch
    import torch_npu  # Registers the target backend.
    import hif8_muon_dropin
    from ..build import cann_root, identity
    from ..queued_launch import add_queue_bindings

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    package = Path(hif8_muon_dropin.__file__).resolve().parent
    sys.path.insert(0, str(package / "_vendor"))
    os.environ["_HIF8_MUON_COMPILE_TARGET"] = target
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    os.environ.setdefault("MAX_JOBS", "2")
    api = __import__("easyasc." + target, fromlist=["DirectLaunchManager", "OpExec"])
    import easyasc.directlaunch as directlaunch
    from .code256_producer_kernels import code256_momentum_g128

    template = inspect.getsource(add_queue_bindings)
    original = '{"momentum_easyasc_producer", "momentum_easyasc_fp32_producer"}'
    if template.count(original) != 1:
        raise RuntimeError("queued producer bridge template changed")
    namespace = {}
    exec(template.replace(original, repr((KERNEL,))), namespace)
    emitter = api.DirectLaunchManager._plugin_source
    api.DirectLaunchManager._plugin_source = staticmethod(
        lambda descriptors: namespace["add_queue_bindings"](emitter(descriptors), descriptors))
    module_name = "hif8_code256_producer_" + target
    directlaunch.MODULE_NAME = module_name
    manager = api.DirectLaunchManager(out_dir=str(output), cann_path=str(cann_root()))
    manager.producer = api.OpExec(code256_momentum_g128)
    rows = 257
    q = torch.empty((1, rows * GROUP), dtype=torch.uint8)
    scale = torch.empty((1, rows), dtype=torch.float32)
    gradient = torch.empty_like(q, dtype=torch.float32)
    ns = torch.empty_like(q, dtype=torch.bfloat16)
    table = torch.empty((1, 256), dtype=torch.float32)
    # Shape symbolic binding supports a flat element count and a scale count.
    manager.producer(q, scale, gradient, table, q, scale, ns, q.numel(), rows, .95, TARGET_MAX,
                     shape_bindings={0: [-1, 0], 1: [-1, 1], 2: [-1, 0], 3: [-1, -1],
                                     4: [-1, 0], 5: [-1, 1], 6: [-1, 0]})
    manager.compile()
    libraries = list(output.glob(module_name + "*.so"))
    if len(libraries) != 1:
        raise RuntimeError("expected one Code256 producer library")
    library = libraries[0]
    record = {"identity": identity(target=target), "sources": _sources(),
              "library": library.name, "library_sha256": _sha(library), "group_size": GROUP,
              "target_amax": TARGET_MAX, "root": "Torch FP32 pow per group"}
    (output / "code256_producer_build.json").write_text(json.dumps(record, indent=2) + "\n")
    print("CODE256_PRODUCER_BUILT", output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=("a5", "a5pr"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.target, args.output)


if __name__ == "__main__":
    main()
