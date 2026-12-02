"""Periodic forward scaling and strict-past moving-average delayed scaling.

This scheduler consumes tile amax from a producer; it never scans the original
weight/activation/gradient. It does not install hooks in third-party attention
or linear operators. Each logical tensor/rank domain needs its own scheduler.
"""

import math

import torch
import torch_npu


class DelayedScaleSchedule:
    """Keep a future encoding scale separate from the scale stored with old q.

    Forward example: interval=10 (or20), history_size=1, target_amax=15.
    Backward example: interval=1, history_size=128, target_amax=224.
    Before a backward history fills, warmup='current' requires the current
    producer's partials at encoding_scale(); this warmup is intentionally not
    represented as dependency-free delayed scaling.
    """

    def __init__(self, codec, initial_scale, *, name, interval=10, history_size=1,
                 target_amax=15., warmup=None, power_of_two=False, margin_period=100):
        if not isinstance(name,str) or not name:
            raise ValueError("name must identify one logical quantization domain")
        if isinstance(interval,bool) or not isinstance(interval,int) or interval<1:
            raise ValueError("interval must be a positive integer")
        if isinstance(history_size,bool) or not isinstance(history_size,int) or not 1<=history_size<=128:
            raise ValueError("history_size must be an integer in[1,128]")
        if not math.isfinite(target_amax) or not 0<target_amax<40960:
            raise ValueError("target_amax must be finite and in(0,40960)")
        warmup=warmup or ("current" if history_size>1 else "calibrated")
        if warmup not in {"current","calibrated"}:
            raise ValueError("warmup must be current or calibrated")
        if isinstance(margin_period,bool) or not isinstance(margin_period,int) or margin_period<1:
            raise ValueError("margin_period must be a positive integer")
        codec._scale(initial_scale)
        self.codec=codec
        self.name=name
        self.interval=interval
        self.history_size=history_size
        self.target_amax=float(target_amax)
        self.warmup=warmup
        self.power_of_two=bool(power_of_two)
        self.margin_period=margin_period
        self.pending_scale=initial_scale
        # One32-byte slot per sample; unused lanes stay zero.
        self.history=torch.zeros((1,history_size*8),dtype=torch.float32,device=codec.device)
        self.observations=0
        self.count=0
        self.cursor=0
        self.ready_event=None
        self.last_statistics=None
        self.last_margin_search=0

    @property
    def needs_current(self):
        return self.warmup=="current" and self.count<self.history_size

    def _wait(self):
        if self.ready_event is not None:
            torch.npu.current_stream(self.codec.device).wait_event(self.ready_event)

    @torch.no_grad()
    def encoding_scale(self, *, current_partials=None):
        """Call before encoding; steady-state uses ONLY completed past samples.

        The event also prevents the next writer reusing tile-stat storage before
        observe_ on a separate stream has finished reading it.
        """
        self._wait()
        if self.needs_current:
            if current_partials is None:
                raise ValueError("history warmup requires current producer partials before quantization")
            return self.codec.scale_from_partials(current_partials,target_amax=self.target_amax,
                                                  power_of_two=self.power_of_two)
        return self.pending_scale

    @torch.no_grad()
    def observe_(self, partials, *, producer_ready=None, check=False):
        """After using the current scale, prepare a scale for a LATER call.

        Call once per chosen sample/step. Weight schedules do not advance on
        skipped optimizer updates. Activation schedules define their own valid
        sample boundary. history_size=1 reads partials only at interval boundaries. Mean
        history collects every sample, even if scale publication is less often.
        With cross-stream producers, pass their recorded ready event.
        """
        self.codec._tensor(partials,torch.float32)
        if partials.dim()!=2 or partials.shape[1]!=8:
            raise ValueError("partials must be(tiles,8), lane0=amax and all other valid lanes zero")
        stream=torch.npu.current_stream(self.codec.device)
        self._wait()
        if producer_ready is not None: stream.wait_event(producer_ready)
        if check and partials.numel() and not bool(((partials[:,1]==0)&torch.isfinite(partials[:,0])&(partials[:,0]>=0)).all().item()):
            raise ValueError("producer recorded invalid/nonfinite quantization input")
        self.observations+=1
        due=self.observations%self.interval==0
        if self.history_size==1 and not due:
            return self.pending_scale
        output=torch.empty((1,8),dtype=torch.float32,device=self.codec.device)
        count=min(self.count+1,self.history_size)
        with torch.npu.device(self.codec.device):
            self.codec._call("master_history_scale",partials.reshape(1,-1),self.history,output,
                             partials.numel(),self.history.numel(),self.cursor,count,self.target_amax,int(self.power_of_two))
        self.cursor=(self.cursor+1)%self.history_size
        self.count=count
        self.last_statistics=output.flatten()[:3]  # scale, instantaneous amax, FIFO mean
        if due:
            # A new allocation; never overwrite state.scale used by existing q.
            self.pending_scale=output.flatten()[:1]
        self.ready_event=torch.npu.Event()
        self.ready_event.record(stream)
        if check: self._check_scale(self.pending_scale)
        return self.pending_scale

    def _check_scale(self,scale):
        self.codec._scale(scale,self.power_of_two)
        if not self.power_of_two and not bool((torch.isfinite(scale)&(scale>=torch.finfo(torch.float32).tiny)).all().item()):
            raise ValueError("paper scale must be positive finite normal FP32")

    @property
    def margin_search_due(self):
        return (self.observations>self.last_margin_search
                and self.observations%self.margin_period==0)

    @torch.no_grad()
    def search_margin_(self,tensor,*,force=False):
        """Paper Eq.(2): full-tensor L2 search, explicitly outside the hot path.

        Call at the checkpoint/I/O scheduling point every100 observations. This
        does7 native quantize/decode evaluations, a current amax and a host sync;
        its cost is NOT automatically hidden or excluded from whole-step timing.
        Search forward A/W before searching the conditioned backward tensor.
        Returns a diagnostic of all candidate errors computed on NPU.
        """
        if not force and not self.margin_search_due:
            raise ValueError("margin search is not due; call every margin_period observations")
        if (tensor.device!=self.codec.device or tensor.dtype not in (torch.float32,torch.bfloat16)
                or not tensor.is_contiguous() or not tensor.numel()):
            raise ValueError("margin search needs the full nonempty contiguous FP32/BF16 domain on the same NPU")
        from .master_codec import scale_from_amax
        self._wait()
        x=tensor.float().reshape(1,-1)
        maximum=x.abs().amax()
        candidates=(15.,28.,56.,112.,224.,384.,768.)
        errors=[]
        for boundary in candidates:
            scale=scale_from_amax(maximum,boundary,power_of_two=self.power_of_two)
            q=torch_npu.npu_quantize(x,scale,None,torch_npu.hifloat8,axis=-1,div_mode=False)
            value=torch_npu.npu_anti_quant(q,torch.ones((1,1),dtype=torch.float32,device=x.device),
                                            dst_dtype=torch.bfloat16,src_dtype=torch_npu.hifloat8).float()
            errors.append(((value/scale-x).square()).sum())
        errors=torch.stack(errors)
        selected=int(errors.argmin().item())  # explicit control sync, at I/O boundary
        self.target_amax=candidates[selected]
        self.last_margin_search=self.observations
        reference=maximum if self.last_statistics is None else self.last_statistics[2:3]
        self.pending_scale=scale_from_amax(reference,self.target_amax,power_of_two=self.power_of_two)
        self.codec.counts["scaling.margin_search"]+=1
        self.codec.counts["scaling.margin_search.native_quantize"]+=len(candidates)
        self.ready_event=torch.npu.Event()
        self.ready_event.record(torch.npu.current_stream(self.codec.device))
        return {"target_amax":self.target_amax,"margin":32768./self.target_amax,
                "candidates":candidates,"squared_error_npu":errors}

    def state_dict(self):
        """Save after the writer and scheduler events are ordered on this stream."""
        self._wait()
        return {"format":"hif8-delayed-scale-v1","name":self.name,"interval":self.interval,
                "history_size":self.history_size,"target_amax":self.target_amax,"warmup":self.warmup,
                "power_of_two":self.power_of_two,"margin_period":self.margin_period,
                "last_margin_search":self.last_margin_search,
                "observations":self.observations,"count":self.count,"cursor":self.cursor,
                "history":self.history.clone(),"pending_scale":self.pending_scale.clone(),
                "last_statistics":None if self.last_statistics is None else self.last_statistics.clone()}

    @classmethod
    def from_state_dict(cls,codec,data,*,check=True):
        if data.get("format")!="hif8-delayed-scale-v1":
            raise ValueError("unknown delayed scaling checkpoint")
        scale=data["pending_scale"].to(device=codec.device)
        result=cls(codec,scale,name=data["name"],interval=int(data["interval"]),
                   history_size=int(data["history_size"]),target_amax=float(data["target_amax"]),warmup=data["warmup"],
                   power_of_two=bool(data["power_of_two"]),margin_period=int(data["margin_period"]))
        history=data["history"].to(device=codec.device)
        codec._tensor(history,torch.float32,result.history.shape)
        result.history=history
        result.observations=int(data["observations"])
        result.count=int(data["count"])
        result.cursor=int(data["cursor"])
        result.last_margin_search=int(data["last_margin_search"])
        if data.get("last_statistics") is not None:
            result.last_statistics=data["last_statistics"].to(device=codec.device)
            codec._tensor(result.last_statistics,torch.float32,(3,))
        if not (0<=result.count<=result.history_size and 0<=result.cursor<result.history_size
                and result.observations>=result.count):
            raise ValueError("invalid delayed scaling checkpoint counters")
        if check:
            result._check_scale(scale)
            if not bool((torch.isfinite(history)&(history>=0)).all().item()):
                raise ValueError("invalid delayed scaling history")
            if not bool((history.reshape(-1,8)[:,1:]==0).all().item()):
                raise ValueError("delayed scaling history padding must be zero")
        return result
