"""Explicit experimental gamma3 adapter; no compilation or device sync in update_.

FP32 gradients, Nesterov, complete groups of128/512, BF16 NS output. The
production MuonRuntime/config remain unchanged. Build on the target machine.
"""

import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys


class Gamma3Momentum:
    def __init__(self, build_dir, helper_path, *, device, group_size=128, m=15.):
        import torch
        from hif8_muon_dropin.build import identity
        from hif8_muon_dropin.hardware import runtime_device

        self.group_size,self.m=group_size,float(m)
        if group_size not in (128,512) or not math.isfinite(self.m) or self.m<=0:
            raise ValueError("gamma3 adapter requires group_size128/512 and finite m>0")
        self.device=torch.device(device)
        if self.device.type!="npu" or self.device.index is None:
            raise ValueError("pass the existing gradient's explicit NPU device")
        record=json.loads((Path(build_dir)/"gamma3_build.json").read_text())
        target=runtime_device(self.device.index)["target"]
        if record["identity"]!=identity(target=target):
            raise RuntimeError("gamma3 ABI/CANN/source mismatch; rebuild with the training Python/CANN")
        library=Path(record["library"])
        if hashlib.sha256(library.read_bytes()).hexdigest()!=record["library_sha256"]:
            raise RuntimeError("gamma3 library hash differs; rebuild")
        name=library.name.split(".")[0]
        self.module=sys.modules.get(name)
        if self.module is not None and Path(self.module.__file__).resolve()!=library.resolve():
            raise RuntimeError("different gamma3 builds cannot share one Python process")
        if self.module is None:
            spec=importlib.util.spec_from_file_location(name,library)
            self.module=importlib.util.module_from_spec(spec)
            spec.loader.exec_module(self.module)
            sys.modules[name]=self.module
        helper_path=Path(helper_path).resolve()
        spec=importlib.util.spec_from_file_location("original_gamma3_helper",helper_path)
        self.helper=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.helper)
        self.helper._IMPL,self.helper._ANNOUNCED="cube_lut",True
        with torch.npu.device(self.device):
            self.lookup=self.helper.table_for(self.device)[:32768].contiguous().reshape(1,-1)
        self.report={"gamma":3.,"group_size":group_size,"m":self.m,"target":target,
                     "implementation":"gamma3_cann_full_fusion_native_queue",
                     "library_sha256":record["library_sha256"],
                     "helper_sha256":hashlib.sha256(helper_path.read_bytes()).hexdigest(),
                     "qualification":"experimental; validate on the actual training stack before use"}

    def _input(self, tensor):
        import torch
        if tensor.device!=self.device or tensor.dtype!=torch.float32 or not tensor.is_contiguous():
            raise ValueError("gamma3 requires contiguous FP32 input on the configured NPU")
        if not tensor.numel() or tensor.numel()%self.group_size:
            raise ValueError("gamma3 requires nonempty complete groups; padding is caller-owned")
        return tensor.reshape(-1,self.group_size)

    def encode(self, momentum):
        """One-time FP32-state conversion, never called implicitly by update_."""
        import torch
        import torch_npu
        values=self._input(momentum)
        with torch.no_grad(),torch.npu.device(self.device):
            q,scale=torch_npu.npu_dynamic_quant(self.helper.forward(values,3.).bfloat16(),
                dst_type=torch_npu.hifloat8,quant_mode="pertoken",dst_type_max=self.m)
        return q,scale.reshape(1,-1)

    def update_(self, q, scale, gradient, *, beta=.95, out=None):
        """Update q/scale in place and return BF16 Nesterov input in gradient shape.

        q/scale must use this exact gamma3/group/m codec. A gamma2.5 checkpoint
        needs an explicit conversion through its original decoder first.
        """
        import torch
        g=self._input(gradient)
        rows=g.shape[0]
        if not math.isfinite(float(beta)):
            raise ValueError("beta must be finite")
        if (q.device!=self.device or q.dtype!=torch.uint8 or not q.is_contiguous()
                or q.numel()!=gradient.numel() or scale.device!=self.device
                or scale.dtype!=torch.float32 or not scale.is_contiguous() or scale.numel()!=rows):
            raise ValueError("invalid gamma3 q/FP32 scale storage")
        if out is None:
            out=torch.empty_like(gradient,dtype=torch.bfloat16)
        if (out.device!=self.device or out.dtype!=torch.bfloat16
                or not out.is_contiguous() or out.shape!=gradient.shape):
            raise ValueError("out must be contiguous BF16 with gradient shape/device")
        with torch.no_grad(),torch.npu.device(self.device):
            stream=torch.npu.current_stream(self.device)
            for tensor in (q,scale,gradient,out,self.lookup):
                tensor.record_stream(stream)
            getattr(self.module,"momentum_gamma3_g{}_cann_queued".format(self.group_size))(
                q.reshape(-1,self.group_size),scale.reshape(1,-1),g,self.lookup,
                q.reshape(-1,self.group_size),scale.reshape(1,-1),out.reshape(-1,self.group_size),
                rows,float(beta),self.m)
        return out
