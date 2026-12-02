"""1118 Code256 momentum with official TorchNPU HiF8 dynamic quantization."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

from .code256_producer import Code256Producer, GROUP, TARGET_MAX

KERNEL = "code256_momentum_g128_prequant"
MANIFEST = "code256_native_quant_build.json"
# Dense row-major ACL formats: NCHW, ND, NCDHW.
_LINEAR_NPU_FORMATS = (0, 2, 30)


def has_linear_npu_storage(tensor):
    """Check the physical layout behind a logically contiguous NPU tensor."""
    import torch_npu

    return torch_npu.get_npu_format(tensor) in _LINEAR_NPU_FORMATS


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _sources():
    directory = Path(__file__).resolve().parent
    return {name: _sha(directory / name) for name in (
        "code256_native_quant.py", "code256_native_quant_kernels.py",
        "code256_producer.py", "code256_producer_kernels.py",
    )}


def native_hif8_quant(cubed, *, dst_type_max=TARGET_MAX):
    """Encode the BF16 companding output with the official per-token operator."""
    import torch_npu

    return torch_npu.npu_dynamic_quant(
        cubed, dst_type=torch_npu.hifloat8, quant_mode="pertoken", dst_type_max=dst_type_max,
    )


def encode_native_momentum(momentum):
    """Encode a fresh FP32 momentum or an unaligned tail with the 1118 recipe."""
    import torch.nn.functional as F

    values = momentum.reshape(-1).float()
    padding = (-values.numel()) % GROUP
    if padding:
        values = F.pad(values, (0, padding))
    values = values.reshape(-1, GROUP)
    return native_hif8_quant((values * values * values).bfloat16())


def _independent_inputs(updates):
    spans = []
    for q, scale, grad, _ in updates:
        for tensor in (q, scale, grad):
            begin = tensor.data_ptr()
            spans.append((begin, begin + tensor.numel() * tensor.element_size()))
    spans.sort()
    return all(left[1] <= right[0] for left, right in zip(spans, spans[1:]))


class Code256NativeQuantProducer(Code256Producer):
    """Fuse decode/update/Nesterov/cube, then write back native q and FP32 scale."""

    def __init__(self, build_dir, *, device, table):
        import torch
        from ..build import identity
        from ..hardware import runtime_device

        self.device = torch.device(device)
        if self.device.type != "npu" or self.device.index is None:
            raise ValueError("use the gradient's explicit NPU device")
        if (table.device != self.device or table.dtype != torch.float32 or table.numel() != 256
                or not table.is_contiguous() or table.data_ptr() % 32
                or not has_linear_npu_storage(table)):
            raise ValueError("use the aligned device-local FP32 Code256 table in dense storage")
        self.table = table.view(1, -1)
        root = Path(build_dir).resolve()
        record = json.loads((root / MANIFEST).read_text())
        target = runtime_device(self.device.index)["target"]
        if record["identity"] != identity(target=target) or record["sources"] != _sources():
            raise RuntimeError("native-quant Code256 sources or ABI differ, rebuild on the target stack")
        library = root / record["library"]
        if _sha(library) != record["library_sha256"]:
            raise RuntimeError("native-quant Code256 library hash differs")
        name = library.name.split(".")[0]
        module = sys.modules.get(name)
        if module is None:
            spec = importlib.util.spec_from_file_location(name, library)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            sys.modules[name] = module
        elif Path(module.__file__).resolve() != library:
            raise RuntimeError("only one native-quant Code256 build may share a process")
        self.record = record
        self.launch = getattr(module, KERNEL + "_queued")

    def supports(self, q, scale, grad):
        return (super().supports(q, scale, grad)
                and all(has_linear_npu_storage(tensor) for tensor in (q, scale, grad)))

    def _prequant_into(self, q, grad, roots, cubed, ns, beta, stream):
        for tensor in (q, grad, roots, self.table, cubed, ns):
            tensor.record_stream(stream)
        self.launch(q.view(1, -1), roots.view(1, -1), grad.view(1, -1), self.table,
                    cubed.view(1, -1), ns.view(1, -1), grad.numel(), q.shape[0], float(beta))

    def _update_ready(self, q, scale, grad, beta):
        import torch

        with torch.no_grad(), torch.npu.device(self.device):
            roots = scale.view(1, -1).pow(1.0 / 3.0)
            cubed = torch.empty_like(q, dtype=torch.bfloat16)
            ns = torch.empty_like(grad, dtype=torch.bfloat16)
            stream = torch.npu.current_stream(self.device)
            self._prequant_into(q, grad, roots, cubed, ns, beta, stream)
            new_q, new_scale = native_hif8_quant(cubed)
            q.copy_(new_q)
            scale.copy_(new_scale.reshape_as(scale))
        return ns

    def update_many_(self, updates):
        """Submit independent group128 inputs and quantize one packed BF16 tensor."""
        import torch

        updates = tuple(updates)
        if any(not (self.supports(q, s, g) and self._valid_beta(beta)) for q, s, g, beta in updates):
            raise ValueError("expected supported, device-local group128 momentum inputs")
        rows = [q.shape[0] for q, _, _, _ in updates]
        if len(rows) < 2 or any(n % 8 for n in rows) or not _independent_inputs(updates):
            return [self._update_ready(q, s, g, beta) for q, s, g, beta in updates]

        with torch.no_grad(), torch.npu.device(self.device):
            roots = torch.cat([s.view(-1) for _, s, _, _ in updates]).pow(1.0 / 3.0)
            cube = torch.empty((sum(rows), GROUP), dtype=torch.bfloat16, device=self.device)
            outputs = [torch.empty_like(g, dtype=torch.bfloat16) for _, _, g, _ in updates]
            stream = torch.npu.current_stream(self.device)
            for (q, _, g, beta), root, part, ns in zip(updates, roots.split(rows), cube.split(rows), outputs):
                self._prequant_into(q, g, root, part, ns, beta, stream)
            codes, scales = native_hif8_quant(cube)
            for (q, s, _, _), new_q, new_scale in zip(updates, codes.split(rows), scales.split(rows)):
                q.copy_(new_q)
                s.copy_(new_scale.reshape_as(s))
        return outputs


def build(target, output):
    import inspect
    import os
    import torch
    import torch_npu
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
    from .code256_native_quant_kernels import code256_momentum_g128_prequant

    template = inspect.getsource(add_queue_bindings)
    original = '{"momentum_easyasc_producer", "momentum_easyasc_fp32_producer"}'
    if template.count(original) != 1:
        raise RuntimeError("queued producer bridge template changed")
    namespace = {}
    exec(template.replace(original, repr((KERNEL,))), namespace)
    emitter = api.DirectLaunchManager._plugin_source
    api.DirectLaunchManager._plugin_source = staticmethod(
        lambda descriptors: namespace["add_queue_bindings"](emitter(descriptors), descriptors))
    module_name = "hif8_code256_native_quant_" + target
    directlaunch.MODULE_NAME = module_name
    manager = api.DirectLaunchManager(out_dir=str(output), cann_path=str(cann_root()))
    manager.prequant = api.OpExec(code256_momentum_g128_prequant)
    rows = 257
    q = torch.empty((1, rows * GROUP), dtype=torch.uint8)
    roots = torch.empty((1, rows), dtype=torch.float32)
    grad = torch.empty_like(q, dtype=torch.float32)
    cube = torch.empty_like(q, dtype=torch.bfloat16)
    ns = torch.empty_like(cube)
    table = torch.empty((1, 256), dtype=torch.float32)
    manager.prequant(q, roots, grad, table, cube, ns, q.numel(), rows, .95,
                     shape_bindings={0: [-1, 0], 1: [-1, 1], 2: [-1, 0],
                                     3: [-1, -1], 4: [-1, 0], 5: [-1, 0]})
    manager.compile()
    libraries = list(output.glob(module_name + "*.so"))
    if len(libraries) != 1:
        raise RuntimeError("expected one native-quant Code256 library")
    library = libraries[0]
    record = {"identity": identity(target=target), "sources": _sources(), "library": library.name,
              "library_sha256": _sha(library), "group_size": GROUP, "target_amax": TARGET_MAX,
              "encode": "torch_npu.npu_dynamic_quant"}
    (output / MANIFEST).write_text(json.dumps(record, indent=2) + "\n")
    print("CODE256_NATIVE_QUANT_BUILT", output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=("a5", "a5pr"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.target, args.output)


if __name__ == "__main__":
    main()
