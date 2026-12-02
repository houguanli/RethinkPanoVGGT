"""Target-local build and ABI-checked loading; never compile inside step()."""

import argparse
from functools import lru_cache
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys
import sysconfig

from .hardware import PROFILES, build_target

MODULE_PREFIX = "hif8_muon_ops_v3_"
PACKAGE_ROOT = Path(__file__).resolve().parent


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cann_root(value=None):
    value = value or os.getenv("ASCEND_HOME_PATH")
    if not value:
        raise RuntimeError("source the target CANN set_env.sh, or pass --cann-path; CANN is not installed by this package")
    root = Path(value).expanduser().resolve()
    if root.name in {"x86_64-linux", "aarch64-linux"}:
        root = root.parent
    return root


@lru_cache(maxsize=4)
def identity(cann_path=None, target=None):
    import torch
    import torch_npu
    root = cann_root(cann_path)
    target = build_target(target)
    version_files = ["share/info/runtime/version.info", "share/info/asc-devkit/version.info",
                     "share/info/bisheng-compiler/version.info", "version.cfg"]
    versions = {name: _sha(root / name) for name in version_files if (root / name).is_file()}
    if not versions:
        raise RuntimeError("cannot identify the CANN installation at " + str(root))
    sources = {}
    for directory in [PACKAGE_ROOT / "kernels", PACKAGE_ROOT / "_vendor/easyasc"]:
        for path in sorted(directory.rglob("*")):
            if path.is_file() and path.suffix not in {".pyc", ".so", ".o"} and "__pycache__" not in path.parts:
                sources[str(path.relative_to(PACKAGE_ROOT))] = _sha(path)
    return {"format_version": 3, "module_name": MODULE_PREFIX + target, "target": target,
            "profile": PROFILES[target],
            "python_abi": sysconfig.get_config_var("SOABI"), "python_prefix": sys.prefix,
            "host_arch": platform.machine(), "torch": torch.__version__, "torch_npu": torch_npu.__version__,
            "torch_npu_location": str(Path(torch_npu.__file__).resolve().parent),
            "cann_components": versions, "builder_sha256": _sha(Path(__file__)),
            "queue_bridge_sha256": _sha(PACKAGE_ROOT / "queued_launch.py"), "sources": sources}


def default_build_dir(cann_path=None, target=None):
    if os.getenv("HIF8_MUON_BUILD_DIR"):
        return Path(os.environ["HIF8_MUON_BUILD_DIR"]).expanduser().resolve()
    digest = hashlib.sha256(json.dumps(identity(cann_path, target), sort_keys=True).encode()).hexdigest()[:20]
    cache = Path(os.getenv("XDG_CACHE_HOME", str(Path.home() / ".cache")))
    return cache / "hif8_muon_dropin" / digest


def _checked_library(directory, current_identity):
    metadata = directory / "build_manifest.json"
    if not metadata.is_file():
        raise RuntimeError("EasyASC producer is not built at {}. Run install.sh or python -m hif8_muon_dropin.build".format(directory))
    data = json.loads(metadata.read_text())
    if data["identity"] != current_identity:
        raise RuntimeError("EasyASC cache ABI/source/CANN mismatch; rebuild using this training Python and CANN")
    library = directory / data["library"]
    if not library.is_file() or _sha(library) != data["library_sha256"]:
        raise RuntimeError("EasyASC library hash differs from its build manifest; rebuild before training")
    return library


@lru_cache(maxsize=4)
def load_library(build_dir=None, target=None):
    import fcntl
    current = identity(target=target)
    module_name = current["module_name"]
    directory = Path(build_dir).expanduser().resolve() if build_dir else default_build_dir(target=target)
    if not (directory / ".build.lock").is_file():
        raise RuntimeError("missing EasyASC build at {}; run the one-click installer first".format(directory))
    with (directory / ".build.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        library = _checked_library(directory, current)
        existing = sys.modules.get(module_name)
        if existing is not None:
            if Path(existing.__file__).resolve() != library.resolve():
                raise RuntimeError("two different Muon producer builds cannot be loaded in one Python process")
            return existing
        spec = importlib.util.spec_from_file_location(module_name, library)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[module_name] = module
        return module


def build(build_dir=None, cann_path=None, force=False, target=None):
    if sys.platform != "linux":
        raise RuntimeError("compile EasyASC on the Linux Ascend training machine; use --skip-build for source-only install")
    import fcntl
    import torch
    root = cann_root(cann_path)
    target = build_target(target)
    os.environ["ASCEND_HOME_PATH"] = str(root)
    current = identity(str(root), target)
    module_name = current["module_name"]
    directory = Path(build_dir).expanduser().resolve() if build_dir else default_build_dir(str(root), target)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".build.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not force and (directory / "build_manifest.json").exists():
            library = _checked_library(directory, current)
            print("BUILD_CACHE_VERIFIED", library, flush=True)
            return directory
        # The vendored namespace is visible only in this dedicated build
        # process. It does not replace an EasyASC installed in the training env.
        sys.path.insert(0, str(PACKAGE_ROOT / "_vendor"))
        # DirectLaunchManager invokes `python`; bind it to this interpreter's
        # bin directory so a different system Python cannot build the extension.
        os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
        os.environ.setdefault("MAX_JOBS", "2")
        os.environ["_HIF8_MUON_COMPILE_TARGET"] = target
        import easyasc.directlaunch as directlaunch
        api = __import__(PROFILES[target]["api"], fromlist=["DirectLaunchManager", "OpExec"])
        DirectLaunchManager, OpExec = api.DirectLaunchManager, api.OpExec
        from .queued_launch import add_queue_bindings
        original_emitter = getattr(DirectLaunchManager, "_muon_original_emitter", DirectLaunchManager._plugin_source)
        DirectLaunchManager._muon_original_emitter = staticmethod(original_emitter)
        DirectLaunchManager._plugin_source = staticmethod(
            lambda descs: add_queue_bindings(original_emitter(descs), descs))
        from .kernels.muon_producer import momentum_easyasc_producer
        from .kernels.muon_fp32 import momentum_easyasc_fp32_producer
        directlaunch.MODULE_NAME = module_name
        manager = DirectLaunchManager(out_dir=str(directory), cann_path=str(root))
        manager.producer = OpExec(momentum_easyasc_producer)
        manager.fp32_control = OpExec(momentum_easyasc_fp32_producer)
        # Shape metadata only. These empty CPU tensors are never reference data
        # and no kernel is run during source generation or compilation.
        rows = 257
        q = torch.empty((rows, 128), dtype=torch.uint8)
        scales = torch.empty((1, rows), dtype=torch.float32)
        gradient = torch.empty((rows, 128), dtype=torch.float32)
        output = torch.empty((rows, 128), dtype=torch.bfloat16)
        manager.producer(q, scales, gradient, q, scales, output, rows, .95, 15.0,
                         shape_bindings={0: [0, -1], 1: [-1, 0], 2: [0, -1],
                                         3: [0, -1], 4: [-1, 0], 5: [0, -1]})
        manager.fp32_control(gradient, gradient, gradient, output, rows, .95,
                             shape_bindings={0: [0, -1], 1: [0, -1], 2: [0, -1], 3: [0, -1]})
        manager.compile()
        libraries = list(directory.glob(module_name + "*.so"))
        if len(libraries) != 1:
            raise RuntimeError("build must produce exactly one Python extension")
        data = {"identity": current, "cann_root": str(root), "library": libraries[0].name,
                "library_sha256": _sha(libraries[0]), "npu_executed": False,
                "qualification": "build_only; target-NPU long-run and actual training required"}
        temporary = directory / "build_manifest.json.tmp"
        temporary.write_text(json.dumps(data, indent=2) + "\n")
        temporary.replace(directory / "build_manifest.json")
        print("BUILD_PASSED; NPU_NOT_RUN", directory, flush=True)
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir")
    parser.add_argument("--cann-path")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--target", choices=["auto", "a5", "a5pr"], default=None)
    args = parser.parse_args()
    build(args.build_dir, args.cann_path, args.force, args.target)


if __name__ == "__main__":
    main()
