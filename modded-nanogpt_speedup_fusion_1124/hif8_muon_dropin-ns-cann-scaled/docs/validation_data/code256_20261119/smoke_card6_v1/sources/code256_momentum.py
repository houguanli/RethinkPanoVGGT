"""Target-local Code256 full momentum fusion, with TorchNPU FP32 scale roots.

The update includes the grouped scale-root pow and one EasyASC producer. It
preserves the caller's 256-entry NPU FP32 code-root table. NS, communication,
clip and parameter updates remain with the original optimizer.
"""

import argparse
import hashlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import sys


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Code256Momentum:
    """Construct once per device/group/m; keep q and scale as optimizer state."""

    def __init__(self, build_dir, table, *, device, group_size=128, dst_type_max=224.):
        import torch
        from hif8_muon_dropin.build import identity
        from hif8_muon_dropin.hardware import runtime_device

        self.device = torch.device(device)
        self.group_size, self.m = group_size, float(dst_type_max)
        if self.device.type != "npu" or self.device.index is None:
            raise ValueError("pass an explicit NPU device")
        if group_size not in (128, 512) or not math.isfinite(self.m) or self.m <= 0:
            raise ValueError("expected group128/512 and finite dst_type_max > 0")
        if (table.device != self.device or table.dtype != torch.float32 or table.numel() != 256
                or not table.is_contiguous() or table.data_ptr() % 32):
            raise ValueError("pass the existing aligned 256-entry NPU FP32 code-root table")
        self.table = table.reshape(1, 256)
        root = Path(build_dir).resolve()
        record = json.loads((root / "code256_momentum_build.json").read_text())
        target = runtime_device(self.device.index)["target"]
        if record["identity"] != identity(target=target):
            raise RuntimeError("Code256 momentum ABI/CANN/source mismatch; rebuild locally")
        for name, expected in record["source_sha256"].items():
            if _sha(Path(__file__).with_name(name)) != expected:
                raise RuntimeError("Code256 momentum sources changed; rebuild locally")
        library = root / record["library"]
        if _sha(library) != record["library_sha256"]:
            raise RuntimeError("Code256 momentum library hash differs")
        name = library.name.split(".")[0]
        module = sys.modules.get(name)
        if module is not None and Path(module.__file__).resolve() != library:
            raise RuntimeError("different Code256 momentum builds cannot share one process")
        if module is None:
            spec = importlib.util.spec_from_file_location(name, library)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            sys.modules[name] = module
        self.module, self.record = module, record

    def _gradient(self, gradient):
        import torch
        if (gradient.device != self.device or gradient.dtype != torch.float32
                or not gradient.is_contiguous() or gradient.data_ptr() % 32
                or not gradient.numel() or gradient.numel() % self.group_size):
            raise ValueError("expected aligned contiguous FP32 gradient with complete groups")
        return gradient.reshape(-1, self.group_size)

    def encode(self, momentum):
        """Explicit one-time state initialization with native dynamic quant."""
        import torch
        import torch_npu
        values = self._gradient(momentum)
        with torch.no_grad(), torch.npu.device(self.device):
            cubed = (values * values * values).bfloat16()
            codes, scales = torch_npu.npu_dynamic_quant(
                cubed, dst_type=torch_npu.hifloat8, quant_mode="pertoken", dst_type_max=self.m)
        return codes, scales

    def update_(self, codes, scales, gradient, *, beta=.95, out=None):
        """Write q/scale in place; return BF16 Nesterov input in gradient shape.

        Input gradient must already have completed unscale, reduction and clip.
        The FP32 momentum exists only inside the producer, never as GM storage.
        The old scale root uses the same TorchNPU pow as split Code256 decoding.
        """
        import torch
        values = self._gradient(gradient)
        rows = values.shape[0]
        if not math.isfinite(float(beta)):
            raise ValueError("beta must be finite")
        if (codes.device != self.device or codes.dtype != torch.uint8
                or not codes.is_contiguous() or codes.shape != values.shape
                or codes.data_ptr() % 32 or scales.device != self.device
                or scales.dtype != torch.float32 or not scales.is_contiguous()
                or scales.numel() != rows or scales.data_ptr() % 32):
            raise ValueError("q/FP32 scale must match this Code256 gradient/group codec")
        if out is None:
            out = torch.empty_like(gradient, dtype=torch.bfloat16)
        if (out.device != self.device or out.dtype != torch.bfloat16 or out.shape != gradient.shape
                or not out.is_contiguous() or out.data_ptr() % 32):
            raise ValueError("out must be aligned contiguous BF16 with the gradient shape/device")
        with torch.no_grad(), torch.npu.device(self.device):
            roots = scales.reshape(1, -1).pow(1. / 3.)
            stream = torch.npu.current_stream(self.device)
            for tensor in (codes, scales, gradient, out, self.table, roots):
                tensor.record_stream(stream)
            getattr(self.module, "momentum_code256_g{}_queued".format(self.group_size))(
                codes, roots, values, self.table, codes, scales.reshape(1, -1),
                out.reshape(-1, self.group_size), rows, float(beta), self.m)
        return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=("a5", "a5pr"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch
    import torch_npu  # noqa: F401
    import hif8_muon_dropin
    from hif8_muon_dropin.build import cann_root, identity
    from hif8_muon_dropin.queued_launch import add_queue_bindings

    destination = args.output.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    package = Path(hif8_muon_dropin.__file__).resolve().parent
    sys.path.insert(0, str(package / "_vendor"))
    os.environ["_HIF8_MUON_COMPILE_TARGET"] = args.target
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    os.environ.setdefault("MAX_JOBS", "2")
    api = __import__("easyasc." + args.target, fromlist=["DirectLaunchManager", "OpExec"])
    import easyasc.directlaunch as directlaunch
    kernel_path = Path(__file__).with_name("code256_momentum_kernel.py")
    spec = importlib.util.spec_from_file_location("code256_momentum_source", kernel_path)
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    loaded, generated = [], []
    for group in (128, 512):
        name, text = generator.source(group)
        path = destination / (name + ".py")
        path.write_text(text)
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        loaded.append((name, group, getattr(module, name)))
        generated.append({"name": name, "group_size": group, "sha256": _sha(path)})
    template = inspect.getsource(add_queue_bindings)
    former = '{"momentum_easyasc_producer", "momentum_easyasc_fp32_producer"}'
    if template.count(former) != 1:
        raise RuntimeError("queued bridge template changed")
    namespace = {}
    exec(template.replace(former, repr(tuple(item[0] for item in loaded))), namespace)
    emit = api.DirectLaunchManager._plugin_source
    api.DirectLaunchManager._plugin_source = staticmethod(
        lambda descriptors: namespace["add_queue_bindings"](emit(descriptors), descriptors))
    directlaunch.MODULE_NAME = "hif8_code256_momentum_" + args.target
    manager = api.DirectLaunchManager(out_dir=str(destination), cann_path=str(cann_root()))
    rows = 257
    table = torch.empty((1, 256), dtype=torch.float32)
    roots = torch.empty((1, rows), dtype=torch.float32)
    scales = torch.empty_like(roots)
    for name, group, kernel in loaded:
        setattr(manager, name, api.OpExec(kernel))
        q = torch.empty((rows, group), dtype=torch.uint8)
        gradient = torch.empty((rows, group), dtype=torch.float32)
        ns = torch.empty_like(gradient, dtype=torch.bfloat16)
        getattr(manager, name)(q, roots, gradient, table, q, scales, ns, rows, .95, 224.,
            shape_bindings={0: [0, -1], 1: [-1, 0], 2: [0, -1], 3: [-1, -1],
                            4: [0, -1], 5: [-1, 0], 6: [0, -1]})
    manager.compile()
    libraries = list(destination.glob(directlaunch.MODULE_NAME + "*.so"))
    if len(libraries) != 1:
        raise RuntimeError("expected one Code256 momentum extension")
    library = libraries[0]
    files = [Path(__file__).resolve(), kernel_path]
    record = {"identity": identity(target=args.target), "library": library.name,
              "library_sha256": _sha(library), "generated": generated,
              "source_sha256": {path.name: _sha(path) for path in files}}
    (destination / "code256_momentum_build.json").write_text(json.dumps(record, indent=2) + "\n")
    print("CODE256_MOMENTUM_BUILD_ONLY", destination, flush=True)


if __name__ == "__main__":
    main()
