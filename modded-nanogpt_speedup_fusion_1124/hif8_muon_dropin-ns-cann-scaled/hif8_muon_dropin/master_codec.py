"""HiF8+INT16 master storage with native quantization and fused arithmetic.

split = torch_npu.npu_quantize(FP32) + one fused compensation/byte-copy kernel.
merge = one fused FP32 reconstruction kernel. update_ uses bounded workspace,
fusing reconstruction/decay/add before the native quantizer and compensation.
"""

from collections import Counter
from dataclasses import dataclass
import math

import torch
import torch_npu

TILE = 8192
FORMAT = "hif8-int16-s1-native-v1"


@dataclass
class MasterState:
    q: torch.Tensor
    rho: torch.Tensor
    scale: torch.Tensor
    partials: torch.Tensor
    version: int = 0
    next_scale: object = None
    scaling_mode: str = "fixed"
    partials_valid: bool = True

    def storage_bytes(self):
        """Persistent q/rho/scale only; stats/workspace are reported separately."""
        return sum(x.numel()*x.element_size() for x in (self.q,self.rho,self.scale))

    def state_dict(self):
        """Call on the writer stream after the relevant version is ready."""
        return {"format":FORMAT,"format_version":1,"version":self.version,"scaling_mode":self.scaling_mode,
                "q":self.q.clone(),"rho":self.rho.clone(),"scale":self.scale.clone(),
                "next_scale":None if self.next_scale is None else self.next_scale.clone()}


def scale_from_amax(maximum, target_amax=15., *, power_of_two=True):
    """NPU scalar scale preparation; caller chooses current or historical amax."""
    if maximum.device.type!="npu" or maximum.dtype!=torch.float32 or maximum.numel()!=1:
        raise ValueError("amax must be one NPU FP32 value")
    if not math.isfinite(target_amax) or not 0<target_amax<40960:
        raise ValueError("target_amax must be finite and in(0,40960)")
    ratio=torch.div(torch.full_like(maximum,target_amax),torch.where(maximum>0,maximum,torch.ones_like(maximum)))
    if not power_of_two:
        return torch.where(maximum>0,ratio,torch.ones_like(ratio)).reshape(1).contiguous()
    exponent=((ratio.reshape(1).view(torch.int32)>>23)&255)-127
    scale=((exponent+127)<<23).view(torch.float32)
    return torch.where(maximum>0,scale,torch.ones_like(scale)).contiguous()


def choose_scale(weight, target_amax=15., *, power_of_two=True):
    """Current-weight NPU calibration. Its reduction is part of current-scaling cost."""
    if weight.device.type!="npu" or weight.dtype!=torch.float32 or not weight.is_contiguous():
        raise ValueError("scale calibration requires contiguous NPU FP32 weights")
    maximum=weight.abs().amax() if weight.numel() else torch.zeros((),dtype=torch.float32,device=weight.device)
    return scale_from_amax(maximum,target_amax,power_of_two=power_of_two)


class MasterCodec:
    def __init__(self, *, device, build_dir=None, chunk_elements=2**24):
        from .hardware import runtime_device
        from .master_build import load_master_library
        self.device=torch.device(device)
        if self.device.type!="npu" or self.device.index is None:
            raise ValueError("pass the existing weight's explicit NPU device")
        if isinstance(chunk_elements,bool) or not isinstance(chunk_elements,int) or chunk_elements<TILE or chunk_elements%TILE:
            raise ValueError("chunk_elements must be a positive multiple of8192")
        self.chunk_elements=chunk_elements
        self.hardware=runtime_device(self.device.index)
        self.module=load_master_library(build_dir,self.hardware["target"])
        self.counts=Counter()

    def _tensor(self,x,dtype,shape=None):
        if (not isinstance(x,torch.Tensor) or x.device!=self.device or x.dtype!=dtype
                or not x.is_contiguous() or (shape is not None and tuple(x.shape)!=tuple(shape))):
            raise ValueError("master buffers require matching device/shape, expected dtype and contiguous storage")
        if x.numel() and x.data_ptr()%32:
            raise ValueError("master buffer start must be32-byte aligned; use aligned bucket offsets")
        return x

    def _scale(self,scale,check=False):
        self._tensor(scale,torch.float32)
        if scale.numel()!=1:
            raise ValueError("one logical quantization domain requires one FP32 scale")
        if check:
            mantissa=scale.view(torch.int32)&0x7fffff
            if not bool(((mantissa==0)&torch.isfinite(scale)&(scale>0)).all().item()):
                raise ValueError("master encoding scale must be a finite positive normal power of two")

    def _state(self,state):
        if not isinstance(state,MasterState):
            raise TypeError("use MasterState returned by this codec, not momentum q/scale")
        self._tensor(state.q,torch.uint8)
        self._tensor(state.rho,torch.int16,state.q.shape)
        self._scale(state.scale)
        self._tensor(state.partials,torch.float32)
        expected=((state.q.numel()+TILE-1)//TILE,8)
        if tuple(state.partials.shape)!=expected:
            raise ValueError("partials shape must be(ceil(numel/8192),8)")

    @staticmethod
    def _disjoint(out,*inputs):
        if not out.numel(): return
        left,right=out.data_ptr(),out.data_ptr()+out.numel()*out.element_size()
        for tensor in inputs:
            if tensor.numel() and left<tensor.data_ptr()+tensor.numel()*tensor.element_size() and tensor.data_ptr()<right:
                raise ValueError("output/workspace must not overlap read-only master inputs")

    def _call(self,name,*args):
        stream=torch.npu.current_stream(self.device)
        for value in args:
            if isinstance(value,torch.Tensor): value.record_stream(stream)
        getattr(self.module,name+"_queued")(*args)
        self.counts[name]+=1

    def _split_into(self,weight,scale,qout,rho,partials):
        # This is the ONLY HiF8 encoder in the production path. No BF16 cast,
        # hand-written bit packing, or FP32->HiF8 cast in a custom kernel.
        native=torch_npu.npu_quantize(weight.reshape(1,-1),scale.reshape(1),None,
                                     torch_npu.hifloat8,axis=-1,div_mode=False)
        self.counts["torch_npu.npu_quantize"]+=1
        if native.dtype!=torch.uint8:
            raise RuntimeError("native HiF8 quantizer must return the UINT8 carrier on this stack")
        q=native.reshape_as(weight) if qout is None else qout
        self._call("master_rho",weight.reshape(1,-1),native.reshape(1,-1),scale.reshape(1,1),
                   q.reshape(1,-1),rho.reshape(1,-1),partials,weight.numel(),partials.shape[0])
        return q

    @torch.no_grad()
    def split(self,weight,*,scale,rho_out=None,partials_out=None,check=False):
        """FP32 -> native HiF8 q + INT16 rho; no hidden scale selection.

        Supported S1 domain is finite abs(weight*scale)<40960. check=True
        synchronizes to validate scale/status; use at initialization/diagnosis.
        Hot paths use prevalidated scales and may fold status into step checks.
        """
        self._tensor(weight,torch.float32)
        self._scale(scale,check)
        rho=torch.empty_like(weight,dtype=torch.int16) if rho_out is None else self._tensor(rho_out,torch.int16,weight.shape)
        tiles=(weight.numel()+TILE-1)//TILE
        partials=torch.empty((tiles,8),dtype=torch.float32,device=self.device) if partials_out is None else partials_out
        self._tensor(partials,torch.float32,(tiles,8))
        self._disjoint(rho,weight,scale,partials)
        self._disjoint(partials,weight,scale)
        with torch.npu.device(self.device):
            q=self._split_into(weight,scale,None,rho,partials) if weight.numel() else torch.empty_like(weight,dtype=torch.uint8)
        state=MasterState(q,rho,scale,partials)
        if check: self.assert_valid(state)
        return state

    def split_current(self,weight,*,target_amax=15.,rho_out=None,partials_out=None,check=False):
        """Current scaling: amax THIS FP32 input -> scale -> native static quantize."""
        self._tensor(weight,torch.float32)
        scale=choose_scale(weight,target_amax)
        self.counts["scaling.current"]+=1
        state=self.split(weight,scale=scale,rho_out=rho_out,partials_out=partials_out,check=check)
        state.scaling_mode="current"
        return state

    def split_delayed(self,weight,*,scale,rho_out=None,partials_out=None,check=False):
        """Delayed scaling: use supplied historical scale unchanged, no current reduction."""
        self.counts["scaling.delayed"]+=1
        state=self.split(weight,scale=scale,rho_out=rho_out,partials_out=partials_out,check=check)
        state.scaling_mode="delayed"
        return state

    @torch.no_grad()
    def merge(self,state,*,out=None,check=False):
        """One kernel: decode native q, apply signed INT16 compensation, divide scale."""
        self._state(state)
        if check: self.assert_valid(state)
        out=torch.empty_like(state.q,dtype=torch.float32) if out is None else self._tensor(out,torch.float32,state.q.shape)
        self._disjoint(out,state.q,state.rho,state.scale,state.partials)
        if out.numel():
            with torch.npu.device(self.device):
                self._call("master_merge",state.q.reshape(1,-1),state.rho.reshape(1,-1),
                           state.scale.reshape(1,1),out.reshape(1,-1),out.numel())
        return out

    @torch.no_grad()
    def update_(self,state,update,*,lr,adjusted_lr,weight_decay=.1,next_scale=None,workspace=None,check=False):
        """Bounded-scratch merge+update -> native quantize -> fused rho/copy.

        q/rho storage stays in place. Each chunk uses3 calls; statistics refer
        to updated FP32 values before encoding. Caller publishes q/scale/version
        together and must await the writer event before cross-stream consumption.
        """
        self._state(state)
        self._tensor(update,torch.bfloat16,state.q.shape)
        for value in (lr,adjusted_lr,weight_decay):
            if not math.isfinite(float(value)): raise ValueError("update scalars must be finite")
        target=state.scale if next_scale is None else next_scale
        self._scale(target,check)
        if check: self.assert_valid(state)
        total=state.q.numel()
        if total:
            if workspace is None:
                workspace=torch.empty(min(total,self.chunk_elements),dtype=torch.float32,device=self.device)
            self._tensor(workspace,torch.float32)
            capacity=min(workspace.numel(),self.chunk_elements)
            if capacity<total:
                capacity=(capacity//TILE)*TILE
            if capacity<1: raise ValueError("workspace must hold one chunk, at least8192 elements when chunking")
            self._disjoint(workspace,state.q,state.rho,state.scale,target,update,state.partials)
            qflat,rflat,uflat=state.q.flatten(),state.rho.flatten(),update.flatten()
            with torch.npu.device(self.device):
                for start in range(0,total,capacity):
                    count=min(capacity,total-start)
                    w=workspace.flatten()[:count]
                    q,r,u=qflat[start:start+count],rflat[start:start+count],uflat[start:start+count]
                    partials=state.partials[start//TILE:(start+count+TILE-1)//TILE]
                    self._call("master_merge_update",q.reshape(1,-1),r.reshape(1,-1),state.scale.reshape(1,1),
                               u.reshape(1,-1),w.reshape(1,-1),partials,count,partials.shape[0],1.-lr*weight_decay,-adjusted_lr)
                    self._split_into(w,target,q,r,partials)
                    self.counts["update_chunks"]+=1
        state.scale=target
        state.partials_valid=True
        state.next_scale=None
        state.version+=1
        if check: self.assert_valid(state)
        return state

    def update_delayed_(self,state,update,*,scale,lr,adjusted_lr,weight_decay=.1,workspace=None,check=False):
        """Decode with state.scale; encode with supplied delayed/static scale.

        After this call, prepare a FUTURE scale from amax(state) or the existing
        history policy. Keep that separate from state.scale until the next call.
        """
        self.counts["scaling.delayed_update"]+=1
        result=self.update_(state,update,lr=lr,adjusted_lr=adjusted_lr,weight_decay=weight_decay,
                            next_scale=scale,workspace=workspace,check=check)
        result.scaling_mode="delayed"
        return result

    @torch.no_grad()
    def update_current_(self,state,update,*,lr,adjusted_lr,weight_decay=.1,target_amax=15.,workspace=None,check=False):
        """Current scaling of updated FP32 weights in one logical domain.

        Requires full-domain FP32 workspace: current amax must be known before
        encoding any chunk. This memory/cost is explicit, not disguised as the
        bounded delayed path or a change to per-chunk quantization domains.
        """
        self._state(state)
        self._tensor(update,torch.bfloat16,state.q.shape)
        if not all(math.isfinite(float(v)) for v in (lr,adjusted_lr,weight_decay)):
            raise ValueError("update scalars must be finite")
        if check: self.assert_valid(state)
        total=state.q.numel()
        if total:
            if workspace is None: workspace=torch.empty_like(state.q,dtype=torch.float32)
            self._tensor(workspace,torch.float32)
            if workspace.numel()<total:
                raise ValueError("current scaling requires full-domain workspace; use delayed scaling for bounded scratch")
            self._disjoint(workspace,state.q,state.rho,state.scale,update,state.partials)
            w=workspace.flatten()[:total].reshape_as(state.q)
            with torch.npu.device(self.device):
                self._call("master_merge_update",state.q.reshape(1,-1),state.rho.reshape(1,-1),
                           state.scale.reshape(1,1),update.reshape(1,-1),w.reshape(1,-1),state.partials,
                           total,state.partials.shape[0],1.-lr*weight_decay,-adjusted_lr)
                state.partials_valid=True
                target=self.prepare_next_scale(state,target_amax=target_amax)
                self._split_into(w,target,state.q,state.rho,state.partials)
            state.scale=target
        state.next_scale=None
        state.partials_valid=True
        state.scaling_mode="current"
        state.version+=1
        self.counts["scaling.current_update"]+=1
        if check: self.assert_valid(state)
        return state

    def assert_valid(self,state):
        """Explicit sync outside throughput-critical submission; never implicit fallback."""
        self._state(state)
        self._scale(state.scale,True)
        if state.q.numel() and not bool((state.partials[:,1]==0).all().item()):
            raise ValueError("native quantization input was nonfinite or abs(weight*scale)>=40960; S1 finite-domain contract violated")

    def amax(self,state):
        self._state(state)
        if not state.partials_valid: raise ValueError("restored checkpoint has no tile statistics; use saved future scale/history until next update")
        return state.partials[:,0].amax() if state.q.numel() else torch.zeros((),dtype=torch.float32,device=self.device)

    def prepare_next_scale(self,state,*,target_amax=15.,out=None,check=False):
        """One small one-core kernel; reads only tile statistics, no master scan.

        Must run after the stats writer event. Can run on another stream, then
        next update waits for its ready event. This preserves state.scale.
        """
        self._state(state)
        if not state.partials_valid: raise ValueError("restored checkpoint has no tile statistics; use saved future scale/history until next update")
        if check: self.assert_valid(state)
        if out is not None: self._disjoint(out,state.q,state.rho,state.scale)
        output=self.scale_from_partials(state.partials,target_amax=target_amax,out=out,check=check)
        state.next_scale=output
        return output

    def scale_from_partials(self,partials,*,target_amax=15.,out=None,power_of_two=True,check=False):
        """Reduce valid zero-padded tile statistics, without scanning the tensor."""
        self._tensor(partials,torch.float32)
        if partials.dim()!=2 or partials.shape[1]!=8:
            raise ValueError("tile statistics must have shape(tiles,8); unused lanes must be zero")
        if not math.isfinite(target_amax) or not 0<target_amax<40960:
            raise ValueError("target_amax must be in(0,40960)")
        if check and partials.numel() and not bool(((partials[:,1]==0)&torch.isfinite(partials[:,0])&(partials[:,0]>=0)).all().item()):
            raise ValueError("invalid input recorded in tile statistics")
        output=torch.empty(1,dtype=torch.float32,device=self.device) if out is None else out
        self._scale(output)
        self._disjoint(output,partials)
        if partials.numel():
            with torch.npu.device(self.device):
                self._call("master_next_scale",partials.reshape(1,-1),output.reshape(1,1),
                           partials.numel(),target_amax,int(power_of_two))
        else:
            output.fill_(1.)
        if check:
            if power_of_two: self._scale(output,True)
            elif not bool((torch.isfinite(output)&(output>=torch.finfo(torch.float32).tiny)).all().item()):
                raise ValueError("scale must be positive finite normal FP32")
        return output

    def load_state_dict(self,data,*,check=True):
        if data.get("format")!=FORMAT or data.get("format_version")!=1:
            raise ValueError("unknown master checkpoint; convert explicitly with its original decoder")
        values=[data[key].to(device=self.device) for key in ("q","rho","scale")]
        tiles=(values[0].numel()+TILE-1)//TILE
        state=MasterState(*values,torch.zeros((tiles,8),dtype=torch.float32,device=self.device),int(data["version"]))
        state.scaling_mode=data.get("scaling_mode","fixed")
        state.partials_valid=False
        if state.scaling_mode not in {"fixed","current","delayed"}: raise ValueError("unknown scaling mode")
        if data.get("next_scale") is not None:
            state.next_scale=data["next_scale"].to(device=self.device)
            self._scale(state.next_scale,check)
        self._state(state)
        if check:
            self._scale(state.scale,True)
            # Restore-time validation; not part of steady-state calls.
            restored=self.merge(state)
            if not bool(torch.isfinite(restored).all().item()):
                raise ValueError("checkpoint contains nonfinite master values")
        return state

    def report(self):
        return {"format":FORMAT,"hardware":dict(self.hardware),"calls":dict(self.counts),
                "quantizer":"torch_npu.npu_quantize(FP32,scale,None,hifloat8,axis=-1,div_mode=False)",
                "chunk_elements":self.chunk_elements,"qualification":"codec only; framework master ownership/q publication remain caller-owned"}
