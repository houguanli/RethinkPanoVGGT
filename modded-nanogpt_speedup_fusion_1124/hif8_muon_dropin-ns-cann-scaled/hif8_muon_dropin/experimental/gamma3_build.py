"""Target-local gamma3 build; CPU tensors supply shapes only, never references."""

import argparse
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", choices=("a5", "a5pr"), required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    import torch
    import torch_npu  # noqa: F401
    import hif8_muon_dropin
    from hif8_muon_dropin.build import cann_root, identity
    from hif8_muon_dropin.experimental.gamma3_kernel import source, prequant_source
    from hif8_muon_dropin.queued_launch import add_queue_bindings

    pkg = Path(hif8_muon_dropin.__file__).resolve().parent
    sys.path.insert(0, str(pkg / "_vendor"))
    os.environ["_HIF8_MUON_COMPILE_TARGET"] = args.target
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    os.environ.setdefault("MAX_JOBS", "2")
    api = __import__("easyasc." + args.target, fromlist=["DirectLaunchManager", "OpExec"])
    import easyasc.directlaunch as directlaunch
    from hif8_muon_dropin.kernels.muon_fp32 import momentum_easyasc_fp32_producer
    from hif8_muon_dropin.kernels.muon_producer import momentum_easyasc_producer
    from hif8_muon_dropin.experimental.lut_proto import inverse_lookup

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    generated = []
    loaded = []
    for group in (128, 512):
        for mode in ("divide", "reciprocal", "cann", "native"):
            name, text = prequant_source(group) if mode=="native" else source(group, mode)
            path = out / (name + ".py")
            path.write_text(text)
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            generated.append({"name": name, "group": group, "scale_math": mode,
                              "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
            loaded.append((name, group, getattr(module, name)))

    # Reuse the existing bridge with an explicit experimental whitelist, in this
    # isolated build process only. The production source and defaults are unchanged.
    queue_source = inspect.getsource(add_queue_bindings)
    old_names = '{"momentum_easyasc_producer", "momentum_easyasc_fp32_producer"}'
    names = ["momentum_easyasc_producer", "momentum_easyasc_fp32_producer"]
    names += [item["name"] for item in generated]
    names += ["inverse_lookup"]
    if queue_source.count(old_names) != 1:
        raise RuntimeError("queue whitelist template changed; inspect before building")
    queue_source = queue_source.replace(old_names, repr(set(names)))
    namespace = {}
    exec(queue_source, namespace)
    emitter = api.DirectLaunchManager._plugin_source
    api.DirectLaunchManager._plugin_source = staticmethod(
        lambda descriptors: namespace["add_queue_bindings"](emitter(descriptors), descriptors))
    directlaunch.MODULE_NAME = "hif8_gamma3_fused_" + args.target
    manager = api.DirectLaunchManager(out_dir=str(out), cann_path=str(cann_root()))
    rows = 257
    lookup = torch.empty((1, 32768), dtype=torch.float32)
    for name, group, kernel in loaded:
        setattr(manager, name, api.OpExec(kernel))
        q = torch.empty((rows, group), dtype=torch.uint8)
        scale = torch.empty((1, rows), dtype=torch.float32)
        gradient = torch.empty((rows, group), dtype=torch.float32)
        ns = torch.empty((rows, group), dtype=torch.bfloat16)
        if "prequant" in name:
            transformed=torch.empty_like(ns)
            getattr(manager,name)(q,scale,gradient,lookup,transformed,ns,rows,.95,
                shape_bindings={0:[0,-1],1:[-1,0],2:[0,-1],3:[-1,-1],4:[0,-1],5:[0,-1]})
        else:
            getattr(manager, name)(q, scale, gradient, lookup, q, scale, ns, rows, .95, 15.,
                shape_bindings={0:[0,-1], 1:[-1,0], 2:[0,-1], 3:[-1,-1],
                                4:[0,-1], 5:[-1,0], 6:[0,-1]})
    manager.old = api.OpExec(momentum_easyasc_producer)
    manager.fp32 = api.OpExec(momentum_easyasc_fp32_producer)
    manager.inverse = api.OpExec(inverse_lookup)
    q = torch.empty((rows, 128), dtype=torch.uint8)
    scale = torch.empty((1, rows), dtype=torch.float32)
    gradient = torch.empty((rows, 128), dtype=torch.float32)
    ns = torch.empty((rows, 128), dtype=torch.bfloat16)
    manager.old(q, scale, gradient, q, scale, ns, rows, .95, 15.,
        shape_bindings={0:[0,-1],1:[-1,0],2:[0,-1],3:[0,-1],4:[-1,0],5:[0,-1]})
    manager.fp32(gradient, gradient, gradient, ns, rows, .95,
        shape_bindings={0:[0,-1],1:[0,-1],2:[0,-1],3:[0,-1]})
    values = torch.empty((1, 32768), dtype=torch.float32)
    manager.inverse(values, lookup, values, 32768, 16,
        shape_bindings={0:[-1,0],1:[-1,-1],2:[-1,0]})
    manager.compile()
    library = next(out.glob(directlaunch.MODULE_NAME + "*.so"))
    sources = [Path(__file__), Path(__file__).with_name("gamma3_kernel.py"),
               pkg / "queued_launch.py", pkg / "kernels/muon_producer.py",
               pkg / "kernels/muon_fp32.py", pkg / "experimental/lut_proto.py"]
    record = {"scope":"gamma3 build only; target NPU not yet validated", "identity":identity(target=args.target),
              "library":str(library), "library_sha256":hashlib.sha256(library.read_bytes()).hexdigest(),
              "generated":generated, "source_sha256":{str(s):hashlib.sha256(s.read_bytes()).hexdigest() for s in sources}}
    (out / "gamma3_build.json").write_text(json.dumps(record, indent=2) + "\n")
    print("GAMMA3_BUILD_ONLY", out, flush=True)


if __name__ == "__main__":
    main()
