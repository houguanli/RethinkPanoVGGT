"""Target-local build and queued runtime for gamma-3 code256 quant/dequant."""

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


class Code256QDQ:
    """Pass the existing 256-entry FP32 table and grouped input buffers."""

    def __init__(self, build_dir, *, device):
        import torch
        from ..build import identity
        from ..hardware import runtime_device

        self.device = torch.device(device)
        if self.device.type != "npu" or self.device.index is None:
            raise ValueError("pass the input's explicit NPU device")
        root = Path(build_dir).resolve()
        record = json.loads((root / "gamma3_code256_build.json").read_text())
        target = runtime_device(self.device.index)["target"]
        if record["identity"] != identity(target=target):
            raise RuntimeError("gamma3 code256 ABI/CANN mismatch; rebuild locally")
        for name, expected in record["source_sha256"].items():
            if _sha(Path(__file__).with_name(name)) != expected:
                raise RuntimeError("gamma3 code256 sources changed; rebuild locally")
        library = root / record["library"]
        if _sha(library) != record["library_sha256"]:
            raise RuntimeError("gamma3 code256 library hash differs")
        name = library.name.split(".")[0]
        existing = sys.modules.get(name)
        if existing is not None and Path(existing.__file__).resolve() != library:
            raise RuntimeError("only one code256 build may be loaded per process")
        if existing is None:
            spec = importlib.util.spec_from_file_location(name, library)
            existing = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(existing)
            sys.modules[name] = existing
        self.module = existing
        self.record = record

    def _input(self, values, dtype):
        if (values.device != self.device or values.dtype != dtype or not values.is_contiguous()
                or values.ndim != 2 or values.shape[1] not in (128, 512) or not values.shape[0]
                or values.data_ptr() % 32):
            raise ValueError("code256 requires aligned, complete NPU groups of width 128 or 512")
        return values.shape

    def _table(self, table):
        import torch
        if (table.device != self.device or table.dtype != torch.float32 or table.numel() != 256
                or not table.is_contiguous() or table.data_ptr() % 32):
            raise ValueError("expected the aligned device-local FP32 256-entry table")
        return table.reshape(1, 256)

    def _call(self, name, *arguments):
        import torch
        with torch.no_grad(), torch.npu.device(self.device):
            stream = torch.npu.current_stream(self.device)
            for tensor in arguments:
                if isinstance(tensor, torch.Tensor):
                    tensor.record_stream(stream)
            getattr(self.module, name + "_queued")(*arguments)

    def quantize(self, values, table, *, dst_type_max=15., reconstruct_in_kernel=False):
        import torch
        rows, width = self._input(values, torch.float32)
        table = self._table(table)
        target = float(dst_type_max)
        if not math.isfinite(target) or target <= 0:
            raise ValueError("dst_type_max must be finite and positive")
        codes = torch.empty(values.shape, dtype=torch.uint8, device=self.device)
        scales = torch.empty(rows, dtype=torch.float32, device=self.device)
        output = torch.empty_like(values) if reconstruct_in_kernel else values
        self._call("gamma3_code256_quant", values.reshape(1, -1), table, codes.reshape(1, -1),
                   scales.reshape(1, -1), output.reshape(1, -1), values.numel(), rows, width, target,
                   int(reconstruct_in_kernel))
        return codes, scales, output if reconstruct_in_kernel else None

    def dequantize(self, codes, scales, table):
        import torch
        rows, width = self._input(codes, torch.uint8)
        if scales.device != self.device or scales.dtype != torch.float32 or scales.numel() not in (1, rows):
            raise ValueError("expected one FP32 scale per group or one broadcast scale")
        table = self._table(table)
        roots = scales.reshape(-1).pow(1.0 / 3.0).expand(rows).contiguous()
        output = torch.empty(codes.shape, dtype=torch.float32, device=self.device)
        self._call("gamma3_code256_decode", codes.reshape(1, -1), roots.reshape(1, -1), table,
                   output.reshape(1, -1), codes.numel(), rows, width)
        return output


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

    destination = args.output.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    package = Path(hif8_muon_dropin.__file__).resolve().parent
    sys.path.insert(0, str(package / "_vendor"))
    os.environ["_HIF8_MUON_COMPILE_TARGET"] = args.target
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    os.environ.setdefault("MAX_JOBS", "2")
    api = __import__("easyasc." + args.target, fromlist=["DirectLaunchManager", "OpExec"])
    import easyasc.directlaunch as directlaunch
    from . import gamma3_code256_kernels as kernels

    template = inspect.getsource(add_queue_bindings)
    former = '{"momentum_easyasc_producer", "momentum_easyasc_fp32_producer"}'
    if template.count(former) != 1:
        raise RuntimeError("queued bridge template changed")
    namespace = {}
    names = ("gamma3_code256_quant", "gamma3_code256_decode")
    exec(template.replace(former, repr(names)), namespace)
    emit = api.DirectLaunchManager._plugin_source
    api.DirectLaunchManager._plugin_source = staticmethod(
        lambda descriptors: namespace["add_queue_bindings"](emit(descriptors), descriptors))
    directlaunch.MODULE_NAME = "hif8_gamma3_code256_" + args.target
    manager = api.DirectLaunchManager(out_dir=str(destination), cann_path=str(cann_root()))
    manager.quant = api.OpExec(kernels.gamma3_code256_quant)
    manager.decode = api.OpExec(kernels.gamma3_code256_decode)
    rows, width = 37, 128
    x = torch.empty((1, rows * width), dtype=torch.float32)
    q = torch.empty_like(x, dtype=torch.uint8)
    y = torch.empty_like(x)
    scale = torch.empty((1, rows), dtype=torch.float32)
    table = torch.empty((1, 256), dtype=torch.float32)
    manager.quant(x, table, q, scale, y, x.numel(), rows, width, 15., 1,
        shape_bindings={0: [-1, 0], 1: [-1, -1], 2: [-1, 0], 3: [-1, 1], 4: [-1, 0]})
    manager.decode(q, scale, table, y, q.numel(), rows, width,
        shape_bindings={0: [-1, 0], 1: [-1, 1], 2: [-1, -1], 3: [-1, 0]})
    manager.compile()
    libraries = list(destination.glob(directlaunch.MODULE_NAME + "*.so"))
    if len(libraries) != 1:
        raise RuntimeError("expected one gamma3 code256 extension")
    library = libraries[0]
    files = [Path(__file__).resolve(), Path(kernels.__file__).resolve()]
    record = {"identity": identity(target=args.target), "library": library.name,
              "library_sha256": _sha(library), "source_sha256": {path.name: _sha(path) for path in files}}
    (destination / "gamma3_code256_build.json").write_text(json.dumps(record, indent=2) + "\n")
    print("GAMMA3_CODE256_BUILT", destination, flush=True)


if __name__ == "__main__":
    main()
