"""Target-local fused Track-3 EMA momentum; official HiF8 dynamic quantization."""

import argparse
import hashlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import sys

MANIFEST = "nanogpt_momentum_build.json"
KERNELS = ("nanogpt_hif8_prequant", "nanogpt_fp32_update")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _sources():
    directory = Path(__file__).resolve().parent
    return {name: _sha(directory / name) for name in ("nanogpt_momentum.py", "nanogpt_momentum_kernels.py")}


def _dense(tensor):
    import torch_npu
    return torch_npu.get_npu_format(tensor) in (0, 2, 30)


class NanoGPTMomentum:
    """Separate binary/manifest: a PanGu beta*m+g producer cannot be used here."""

    def __init__(self, build_dir, *, device, table=None, group_size=128, dst_type_max=15.):
        import torch
        from hif8_muon_dropin.build import identity
        from hif8_muon_dropin.hardware import runtime_device

        self.device = torch.device(device)
        self.group_size, self.m = group_size, float(dst_type_max)
        if self.device.type != "npu" or self.device.index is None:
            raise ValueError("pass an explicit NPU device")
        if group_size not in (128, 512) or not math.isfinite(self.m) or self.m <= 0:
            raise ValueError("expected group128/512 and finite positive dst_type_max")
        self.table = None
        if table is not None:
            if (table.device != self.device or table.dtype != torch.float32 or table.numel() != 256
                    or not table.is_contiguous() or table.data_ptr() % 32 or not _dense(table)):
                raise ValueError("pass the nanoGPT codec's aligned, dense FP32 Code256 table")
            self.table = table.reshape(1, 256)
        root = Path(build_dir).resolve()
        record = json.loads((root / MANIFEST).read_text())
        target = runtime_device(self.device.index)["target"]
        if record["identity"] != identity(target=target) or record["sources"] != _sources():
            raise RuntimeError("nanoGPT fusion ABI/sources changed; rebuild with the training Python/CANN")
        library = root / record["library"]
        if _sha(library) != record["library_sha256"]:
            raise RuntimeError("nanoGPT fusion library hash differs")
        name = library.name.split(".")[0]
        module = sys.modules.get(name)
        if module is not None and Path(module.__file__).resolve() != library:
            raise RuntimeError("only one nanoGPT fusion build may share a process")
        if module is None:
            spec = importlib.util.spec_from_file_location(name, library)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            sys.modules[name] = module
        self.module, self.record = module, record

    def supports(self, gradient, *, momentum=None, codes=None, scales=None):
        import torch
        if (gradient.device != self.device or gradient.dtype != torch.float32 or not gradient.numel()
                or not gradient.is_contiguous() or gradient.data_ptr() % 32 or not _dense(gradient)):
            return False
        if momentum is not None:
            return (gradient.numel() % 64 == 0 and momentum.shape == gradient.shape
                    and momentum.dtype == torch.float32 and momentum.device == self.device
                    and momentum.is_contiguous() and momentum.data_ptr() % 32 == 0 and _dense(momentum))
        return (self.table is not None and codes is not None and scales is not None
                and codes.device == scales.device == self.device and codes.dtype == torch.uint8
                and scales.dtype == torch.float32 and codes.ndim == 2
                and codes.shape[1] == self.group_size and codes.numel() == gradient.numel()
                and scales.numel() == codes.shape[0]
                and all(t.is_contiguous() and t.data_ptr() % 32 == 0 and _dense(t) for t in (codes, scales)))

    def update_(self, gradient, *, mu, momentum=None, codes=None, scales=None):
        import torch
        import torch_npu
        if not math.isfinite(float(mu)) or not 0. <= float(mu) <= 1.:
            raise ValueError("mu must be finite and in [0,1]")
        if not self.supports(gradient, momentum=momentum, codes=codes, scales=scales):
            raise ValueError("unsupported nanoGPT producer layout/dtype/group; use explicit native fallback")
        with torch.no_grad(), torch.npu.device(self.device):
            ns = torch.empty_like(gradient, dtype=torch.bfloat16)
            stream = torch.npu.current_stream(self.device)
            if momentum is not None:
                for tensor in (momentum, gradient, ns):
                    tensor.record_stream(stream)
                self.module.nanogpt_fp32_update_queued(momentum.reshape(1, -1), gradient.reshape(1, -1),
                    momentum.reshape(1, -1), ns.reshape(1, -1), gradient.numel(), float(mu), 1. - float(mu))
            else:
                roots = scales.reshape(1, -1).pow(1. / 3.)
                cubed = torch.empty_like(codes, dtype=torch.bfloat16)
                for tensor in (codes, scales, gradient, ns, roots, cubed, self.table):
                    tensor.record_stream(stream)
                self.module.nanogpt_hif8_prequant_queued(codes.reshape(1, -1), roots,
                    gradient.reshape(1, -1), self.table, cubed.reshape(1, -1), ns.reshape(1, -1),
                    gradient.numel(), codes.shape[0], self.group_size, float(mu), 1. - float(mu))
                qnew, snew = torch_npu.npu_dynamic_quant(cubed, dst_type=torch_npu.hifloat8,
                    quant_mode="pertoken", dst_type_max=self.m)
                codes.copy_(qnew)
                scales.copy_(snew.reshape_as(scales))
        return ns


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

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    package = Path(hif8_muon_dropin.__file__).resolve().parent
    sys.path.insert(0, str(package / "_vendor"))
    os.environ["_HIF8_MUON_COMPILE_TARGET"] = args.target
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    os.environ.setdefault("MAX_JOBS", "2")
    api = __import__("easyasc." + args.target, fromlist=["DirectLaunchManager", "OpExec"])
    import easyasc.directlaunch as directlaunch
    from . import nanogpt_momentum_kernels as kernels
    template = inspect.getsource(add_queue_bindings)
    original = '{"momentum_easyasc_producer", "momentum_easyasc_fp32_producer"}'
    if template.count(original) != 1:
        raise RuntimeError("queued bridge template changed")
    namespace = {}
    exec(template.replace(original, repr(KERNELS)), namespace)
    emitter = api.DirectLaunchManager._plugin_source
    api.DirectLaunchManager._plugin_source = staticmethod(
        lambda descriptors: namespace["add_queue_bindings"](emitter(descriptors), descriptors))
    # Official 9.2 SDK unpack layouts may omit the legacy ccec_compiler link.
    # Keep this compatibility change local to the nanoGPT build process.
    original_setup = api.DirectLaunchManager._setup_source

    def setup_source(*arguments):
        text = original_setup(*arguments)
        marker = 'BISHENG = os.path.join(CANN, MACHINE + "-linux", "ccec_compiler", "bin", "bisheng")'
        if text.count(marker) != 1:
            raise RuntimeError("EasyASC compiler path template changed")
        text = text.replace(marker, marker + '\nif not os.path.isfile(BISHENG):\n'
            '    BISHENG = os.path.join(CANN, "tools", "bisheng_compiler", "bin", "bisheng")\n'
            'if not os.path.isfile(BISHENG):\n'
            '    raise RuntimeError("CANN bisheng compiler is missing; install the matching development toolkit")')
        headers = '''
for header_root in (os.path.join(CANN, MACHINE + "-linux", "asc", "include"),
                    os.path.join(CANN, MACHINE + "-linux", "tikcpp", "tikcfw")):
    if os.path.isfile(os.path.join(header_root, "kernel_operator.h")):
        for part in ("", "interface", "basic_api", "..", "../impl", "../impl/basic_api"):
            directory = os.path.normpath(os.path.join(header_root, part))
            if os.path.isdir(directory) and directory not in INCLUDE_DIRS:
                INCLUDE_DIRS.append(directory)
'''
        if text.count("kernel_objects = []") != 1:
            raise RuntimeError("EasyASC build template changed")
        return text.replace("kernel_objects = []", headers + "\nkernel_objects = []")

    api.DirectLaunchManager._setup_source = staticmethod(setup_source)
    name = "hif8_nanogpt_momentum_" + args.target
    directlaunch.MODULE_NAME = name
    manager = api.DirectLaunchManager(out_dir=str(output), cann_path=str(cann_root()))
    manager.prequant = api.OpExec(kernels.nanogpt_hif8_prequant)
    manager.fp32 = api.OpExec(kernels.nanogpt_fp32_update)
    rows, width = 257, 128
    g = torch.empty((1, rows * width), dtype=torch.float32)
    q = torch.empty_like(g, dtype=torch.uint8)
    roots = torch.empty((1, rows), dtype=torch.float32)
    cube = torch.empty_like(g, dtype=torch.bfloat16)
    ns = torch.empty_like(cube)
    table = torch.empty((1, 256), dtype=torch.float32)
    manager.prequant(q, roots, g, table, cube, ns, g.numel(), rows, width, .95, 1. - .95,
        shape_bindings={0: [-1, 0], 1: [-1, 1], 2: [-1, 0], 3: [-1, -1], 4: [-1, 0], 5: [-1, 0]})
    manager.fp32(g, g, g, ns, g.numel(), .95, 1. - .95,
        shape_bindings={0: [-1, 0], 1: [-1, 0], 2: [-1, 0], 3: [-1, 0]})
    manager.compile()
    libraries = list(output.glob(name + "*.so"))
    if len(libraries) != 1:
        raise RuntimeError("expected one nanoGPT fusion library")
    library = libraries[0]
    record = {"identity": identity(target=args.target), "sources": _sources(),
              "library": library.name, "library_sha256": _sha(library),
              "momentum_rule": "track3_fp32_lerp_ema_nesterov", "groups": [128, 512],
              "encode": "torch_npu.npu_dynamic_quant", "dst_type_max": "runtime input",
              "ns": "unchanged nanoGPT BF16 12-step Newton-Schulz"}
    (output / MANIFEST).write_text(json.dumps(record, indent=2) + "\n")
    print("NANOGPT_MOMENTUM_BUILD_ONLY", output, flush=True)


if __name__ == "__main__":
    main()
