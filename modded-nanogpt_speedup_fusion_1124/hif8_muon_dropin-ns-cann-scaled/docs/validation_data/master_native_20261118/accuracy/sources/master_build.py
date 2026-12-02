"""Target-local build/ABI-checked loader for native-quantized master codecs."""

import argparse
from copy import deepcopy
from functools import lru_cache
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import sys

from .build import cann_root, identity
from .hardware import build_target, PROFILES

NAMES = ("master_merge", "master_merge_update", "master_rho", "master_next_scale", "master_history_scale")


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def master_identity(target=None,cann_path=None):
    record=deepcopy(identity(cann_path,target))
    record["module_name"]="hif8_master_codec_v1_"+record["target"]
    record["master_kernel_sha256"]=_sha(Path(__file__).with_name("master_kernels.py"))
    record["master_builder_sha256"]=_sha(Path(__file__))
    return record


def default_master_build_dir(target=None,cann_path=None):
    if os.getenv("HIF8_MASTER_BUILD_DIR"):
        return Path(os.environ["HIF8_MASTER_BUILD_DIR"]).expanduser().resolve()
    digest=hashlib.sha256(json.dumps(master_identity(target,cann_path),sort_keys=True).encode()).hexdigest()[:20]
    cache=Path(os.getenv("XDG_CACHE_HOME",str(Path.home()/".cache")))
    return cache/"hif8_muon_dropin"/"master"/digest


def _library(directory,current):
    path=directory/"master_build.json"
    if not path.is_file():
        raise RuntimeError("master codec not built; run python -m hif8_muon_dropin.master_build --target a5|a5pr")
    record=json.loads(path.read_text())
    if record["identity"]!=current:
        raise RuntimeError("master codec ABI/CANN/source mismatch; rebuild with the training Python and CANN")
    library=directory/record["library"]
    if not library.is_file() or _sha(library)!=record["library_sha256"]:
        raise RuntimeError("master codec library hash mismatch; rebuild")
    return library


@lru_cache(maxsize=4)
def load_master_library(build_dir=None,target=None):
    import fcntl
    current=master_identity(target)
    directory=Path(build_dir).expanduser().resolve() if build_dir else default_master_build_dir(target)
    lockpath=directory/".master_build.lock"
    if not lockpath.is_file():
        raise RuntimeError("master codec build missing at "+str(directory))
    with lockpath.open("rb") as lock:
        fcntl.flock(lock,fcntl.LOCK_SH)
        library=_library(directory,current)
        name=current["module_name"]
        existing=sys.modules.get(name)
        if existing is not None:
            if Path(existing.__file__).resolve()!=library.resolve():
                raise RuntimeError("two master codec builds cannot share one Python process")
            return existing
        spec=importlib.util.spec_from_file_location(name,library)
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[name]=module
        return module


def build_master(build_dir=None,*,target=None,cann_path=None,force=False):
    if sys.platform!="linux":
        raise RuntimeError("compile master codec on the Linux Ascend target, using its training Python/CANN")
    import fcntl
    import torch
    import torch_npu  # import registers dtypes; build uses CPU shape metadata only
    import hif8_muon_dropin
    root=cann_root(cann_path)
    target=build_target(target)
    os.environ["ASCEND_HOME_PATH"]=str(root)
    current=master_identity(target,str(root))
    directory=Path(build_dir).expanduser().resolve() if build_dir else default_master_build_dir(target,str(root))
    directory.mkdir(parents=True,exist_ok=True)
    with (directory/".master_build.lock").open("a+b") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (directory/"master_build.json").is_file() and not force:
            print("MASTER_BUILD_VERIFIED",_library(directory,current),flush=True)
            return directory
        pkg=Path(hif8_muon_dropin.__file__).resolve().parent
        sys.path.insert(0,str(pkg/"_vendor"))
        os.environ["_HIF8_MUON_COMPILE_TARGET"]=target
        os.environ["PATH"]=str(Path(sys.executable).parent)+os.pathsep+os.environ.get("PATH","")
        os.environ.setdefault("MAX_JOBS","2")
        api=__import__(PROFILES[target]["api"],fromlist=["DirectLaunchManager","OpExec"])
        import easyasc.directlaunch as directlaunch
        from .queued_launch import add_queue_bindings
        from . import master_kernels
        # Reuse the proven FIFO bridge in this isolated build only, preserving
        # the production momentum bridge and all existing momentum build hashes.
        queue=inspect.getsource(add_queue_bindings)
        literal='{"momentum_easyasc_producer", "momentum_easyasc_fp32_producer"}'
        if queue.count(literal)!=1:
            raise RuntimeError("queue whitelist template changed; inspect master build before continuing")
        namespace={}
        exec(queue.replace(literal,repr(set(NAMES))),namespace)
        original=api.DirectLaunchManager._plugin_source
        api.DirectLaunchManager._plugin_source=staticmethod(
            lambda descriptors:namespace["add_queue_bindings"](original(descriptors),descriptors))
        directlaunch.MODULE_NAME=current["module_name"]
        manager=api.DirectLaunchManager(out_dir=str(directory),cann_path=str(root))
        n=8193
        q=torch.empty((1,n),dtype=torch.uint8)
        rho=torch.empty((1,n),dtype=torch.int16)
        scale=torch.empty((1,1),dtype=torch.float32)
        w=torch.empty((1,n),dtype=torch.float32)
        u=torch.empty((1,n),dtype=torch.bfloat16)
        stats=torch.empty((2,8),dtype=torch.float32)
        manager.merge=api.OpExec(master_kernels.master_merge)
        manager.merge_update=api.OpExec(master_kernels.master_merge_update)
        manager.rho=api.OpExec(master_kernels.master_rho)
        manager.next_scale=api.OpExec(master_kernels.master_next_scale)
        manager.history_scale=api.OpExec(master_kernels.master_history_scale)
        manager.merge(q,rho,scale,w,n,shape_bindings={0:[-1,0],1:[-1,0],2:[-1,-1],3:[-1,0]})
        manager.merge_update(q,rho,scale,u,w,stats,n,2,.998,-.02,
            shape_bindings={0:[-1,0],1:[-1,0],2:[-1,-1],3:[-1,0],4:[-1,0],5:[1,-1]})
        manager.rho(w,q,scale,q,rho,stats,n,2,
            shape_bindings={0:[-1,0],1:[-1,0],2:[-1,-1],3:[-1,0],4:[-1,0],5:[1,-1]})
        manager.next_scale(stats.reshape(1,-1),scale,stats.numel(),15.,1,
            shape_bindings={0:[-1,0],1:[-1,-1]})
        history=torch.empty((1,1024),dtype=torch.float32)
        summary=torch.empty((1,8),dtype=torch.float32)
        manager.history_scale(stats.reshape(1,-1),history,summary,stats.numel(),1024,0,1,224.,0,
            shape_bindings={0:[-1,0],1:[-1,1],2:[-1,-1]})
        manager.compile()
        libs=list(directory.glob(current["module_name"]+"*.so"))
        if len(libs)!=1:
            raise RuntimeError("expected one master codec extension")
        record={"identity":current,"library":libs[0].name,"library_sha256":_sha(libs[0]),
                "encoding":"torch_npu.npu_quantize; FP32 input; div_mode=False",
                "kernels":list(NAMES),"npu_executed":False,"qualification":"build only; validate target NPU before training"}
        temp=directory/"master_build.json.tmp"
        temp.write_text(json.dumps(record,indent=2)+"\n")
        temp.replace(directory/"master_build.json")
        print("MASTER_BUILD_PASSED_NPU_NOT_RUN",directory,flush=True)
    return directory


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target",choices=("auto","a5","a5pr"),default=None)
    p.add_argument("--build-dir")
    p.add_argument("--cann-path")
    p.add_argument("--force",action="store_true")
    args=p.parse_args()
    build_master(args.build_dir,target=args.target,cann_path=args.cann_path,force=args.force)


if __name__=="__main__":
    main()
