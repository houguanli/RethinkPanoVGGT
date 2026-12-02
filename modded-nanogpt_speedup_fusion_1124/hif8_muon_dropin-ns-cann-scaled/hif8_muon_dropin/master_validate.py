"""Same-card NPU accuracy/timing of native-quantized fused master codecs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import statistics
import time
import traceback


def scaling_policies(ctx,args,report,codec):
    """NPU checks of periodic hold, strictly past FIFO mean, warmup and restore."""
    import torch
    from .delayed_scaling import DelayedScaleSchedule
    from .master_codec import scale_from_amax
    report["delayed_policies"]=[]
    report["margin_search"]=[]
    for interval,window,power in ((10,1,True),(20,1,True),(10,1,False),(1,9,False),(1,128,False)):
        label=f"period{interval}_history{window}_power{int(power)}"
        start=torch.ones(1,dtype=torch.float32,device=codec.device)
        policy=ctx.call("policy:init",lambda:DelayedScaleSchedule(codec,start,name=label,
            interval=interval,history_size=window,power_of_two=power,target_amax=224. if window>1 else 15.))
        history=[]
        tolerance=0. if power else 3e-6
        def match_scale(actual,expected):
            return bool(torch.allclose(actual,expected,rtol=tolerance,atol=0.))
        future=start
        checks=[]
        for step in range(1,min(args.steps,512)+1):
            maximum=torch.full((1,),1.+(step%31)*.125,device=codec.device,dtype=torch.float32)
            partials=torch.zeros((3,8),device=codec.device,dtype=torch.float32)
            partials[0,0].copy_(maximum[0]);partials[1,0].copy_(maximum[0]*.5)
            if policy.needs_current:
                expected=ctx.call("policy:warmup_reference",lambda:scale_from_amax(maximum,
                    policy.target_amax,power_of_two=power))
            else:
                expected=future
            chosen=ctx.call("policy:encoding_scale",lambda:policy.encoding_scale(current_partials=partials))
            equal=ctx.call("policy:encoding_check",lambda:match_scale(chosen,expected))
            if not equal: raise AssertionError(label+": scale used current data in delayed phase or warmup differs")
            if window>1 or step%interval==0:
                history.append(maximum)
                history=history[-window:]
                mean=ctx.call("policy:history_mean_reference",lambda:torch.stack(history).mean().reshape(1))
                if step%interval==0:
                    future=ctx.call("policy:future_reference",lambda:scale_from_amax(mean,
                        policy.target_amax,power_of_two=power))
            ctx.call("policy:observe",lambda:policy.observe_(partials))
            equal=ctx.call("policy:future_check",lambda:match_scale(policy.pending_scale,future))
            if not equal:
                diagnostic=ctx.call("policy:failure_diagnostic",lambda:{"step":step,
                    "actual_scale":float(policy.pending_scale.item()),"expected_scale":float(future.item()),
                    "actual_mean":float(policy.last_statistics[2].item()),"expected_mean":float(mean.item()),
                    "maximum":float(maximum.item()),"count":policy.count,"cursor":policy.cursor})
                print("POLICY_DIAGNOSTIC",diagnostic,flush=True)
                raise AssertionError(label+": future mean/scale differs: "+str(diagnostic))
            if step in (1,10,20,127,128,129,137,256,512) or step==min(args.steps,512):
                bit_equal=ctx.call("policy:future_bits",lambda:bool(torch.equal(policy.pending_scale,future)))
                relative_error=ctx.call("policy:future_error",lambda:float(((policy.pending_scale-future).abs()/future).max().item()))
                checks.append({"step":step,"within_tolerance":equal,"bit_equal":bit_equal,"relative_error":relative_error,
                               "count":policy.count,"cursor":policy.cursor,
                               "needs_current_next":policy.needs_current})
            if step==137:
                saved=ctx.call("policy:checkpoint_save",policy.state_dict)
                loaded=ctx.call("policy:checkpoint_load",lambda:DelayedScaleSchedule.from_state_dict(codec,saved))
                same=ctx.call("policy:checkpoint_check",lambda:bool(torch.equal(loaded.history,policy.history)
                    and torch.equal(loaded.pending_scale,policy.pending_scale)))
                if not same: raise AssertionError("FIFO checkpoint lost its scale/history")
                policy=loaded
            if not power and policy.margin_search_due:
                tensor=torch.randn((16,128),dtype=torch.float32,device=codec.device)*.02
                search=ctx.call("policy:margin_search",lambda:policy.search_margin_(tensor))
                selected=search["candidates"].index(search["target_amax"])
                valid=ctx.call("policy:margin_search_check",lambda:bool(
                    search["squared_error_npu"][selected]==search["squared_error_npu"].min()))
                if not valid or policy.margin_search_due: raise AssertionError("margin search selection/cadence failed")
                future=ctx.call("policy:post_margin_future_reference",lambda:scale_from_amax(mean,
                    policy.target_amax,power_of_two=power))
                same=ctx.call("policy:post_margin_future_check",lambda:match_scale(policy.pending_scale,future))
                if not same: raise AssertionError("new margin was not applied to the next-step scale")
                report["margin_search"].append({"policy":label,"observation":step,"valid":valid,
                    "target_amax":search["target_amax"],"candidate_count":len(search["candidates"]),"explicit_sync":True})
        report["delayed_policies"].append({"name":label,"samples":min(args.steps,512),"checks":checks,
            "relative_tolerance":tolerance,
            "scope":"controller arithmetic/timing semantics; not backward GEMM or training loss"})
        print("MASTER_DELAYED_POLICY_PASS",label,min(args.steps,512),flush=True)
    # Large but finite FP32 amax: raw sum of128 such samples overflows, mean
    # must remain finite. This is controller arithmetic, not model convergence.
    maximum=torch.full((1,),1e38,dtype=torch.float32,device=codec.device)
    expected=ctx.call("policy:large_amax_reference",lambda:scale_from_amax(maximum,224.,power_of_two=False))
    policy=ctx.call("policy:large_amax_init",lambda:DelayedScaleSchedule(codec,expected,name="large_amax",
        interval=1,history_size=128,target_amax=224.,power_of_two=False))
    partials=torch.zeros((1,8),dtype=torch.float32,device=codec.device)
    partials[0,0].copy_(maximum[0])
    for _ in range(130):
        ctx.call("policy:large_amax_observe",lambda:policy.observe_(partials,check=True))
    valid=ctx.call("policy:large_amax_check",lambda:bool(torch.allclose(policy.pending_scale,expected,rtol=3e-6,atol=0.)))
    if not valid: raise AssertionError("finite FP32 history overflowed or its mean differs")
    report["large_amax_history"]={"amax":1e38,"samples":130,"history_size":128,"valid":valid}
def exercise(ctx,args,report):
    import torch
    from .master_codec import MasterCodec, MasterState, choose_scale, scale_from_amax, TILE
    from .master_reference import split_reference,merge_reference,update_reference_,update_current_reference_,decode_native
    torch.npu.manual_seed(20261118)
    codec=MasterCodec(device=torch.device("npu:0"),build_dir=args.build_dir,chunk_elements=8192)
    scaling_policies(ctx,args,report,codec)
    report["accuracy"]=[]

    def compare_tensors(label,a,b):
        if a.numel(): return ctx.metrics(label,a,b)
        return ctx.call(label,lambda:{"equal":a.shape==b.shape,"finite":True,"relative_l2":0.,"max_abs":0.})

    def compare(label,a,b):
        checks={"q":compare_tensors(label+":q",a.q,b.q),"rho":compare_tensors(label+":rho",a.rho,b.rho),
                "scale":compare_tensors(label+":scale",a.scale,b.scale)}
        if not all(x["equal"] and x["finite"] for x in checks.values()):
            raise AssertionError(label+" native q/rho/scale mismatch: "+str(checks))
        return checks

    def clone(state):
        return MasterState(state.q.clone(),state.rho.clone(),state.scale.clone(),state.partials.clone(),state.version)

    sizes=(0,1,7,63,64,65,127,128,129,8191,8192,8193,16385,32769,73728,73729)
    for n in sizes:
        w=torch.randn(n,dtype=torch.float32,device="npu:0")*.02
        if n: w[::17]=0
        scale=torch.tensor([256.],dtype=torch.float32,device="npu:0")
        reference=ctx.call("master:tail_reference",lambda:split_reference(w,scale))
        actual=ctx.call("master:tail_fused",lambda:codec.split(w,scale=scale,check=True))
        checks=compare("master:tail",actual,reference)
        restored=ctx.call("master:tail_merge",lambda:codec.merge(actual))
        expected=ctx.call("master:tail_merge_reference",lambda:merge_reference(reference))
        merge=compare_tensors("master:tail_merge_equal",restored,expected)
        maximum_equal=ctx.call("master:tail_amax_equal",lambda:bool(torch.equal(
            codec.amax(actual),w.abs().amax() if n else torch.zeros((),dtype=torch.float32,device=w.device))))
        if not merge["equal"] or not merge["finite"] or not maximum_equal:
            raise AssertionError("fused merge differs: "+str(merge))
        report["accuracy"].append({"kind":"tail","numel":n,"state":checks,"merge":merge,"amax_equal":maximum_equal})
    print("MASTER_TAILS_PASS",list(sizes),flush=True)

    # Native hardware codepoints and +/-one-FP32-ULP around every positive
    # finite midpoint, constructed entirely on NPU.
    def golden_values():
        codes=torch.arange(256,dtype=torch.int32,device="npu:0").to(torch.uint8)
        values=decode_native(codes)
        positive=values[:128]
        positive=positive[torch.isfinite(positive)].sort().values
        mid=(positive[:-1]+positive[1:])*.5
        bits=mid.contiguous().view(torch.int32)
        values=torch.cat((positive,(bits-1).view(torch.float32),mid,(bits+1).view(torch.float32),
                          torch.tensor([40959.,2.**-24,2.**-23],device="npu:0")))
        return torch.cat((values,-values)).contiguous()
    w=ctx.call("master:golden_input",golden_values)
    scale=torch.ones(1,dtype=torch.float32,device="npu:0")
    reference=ctx.call("master:golden_reference",lambda:split_reference(w,scale))
    actual=ctx.call("master:golden_fused",lambda:codec.split(w,scale=scale,check=True))
    checks=compare("master:golden",actual,reference)
    expected=ctx.call("master:golden_merge_ref",lambda:merge_reference(reference))
    restored=ctx.call("master:golden_merge",lambda:codec.merge(actual))
    merge=ctx.metrics("master:golden_merge_equal",restored,expected)
    if not merge["equal"] or not merge["finite"]: raise AssertionError("golden merge mismatch")
    report["accuracy"].append({"kind":"native_midpoint_golden","numel":w.numel(),"state":checks,"merge":merge})
    print("MASTER_NATIVE_GOLDEN_PASS",w.numel(),flush=True)
    report["domain_rejections"]=[]
    for count in (65,128):
        for value in (40960.,float("inf"),float("nan")):
            w=torch.zeros(count,dtype=torch.float32,device="npu:0")
            w[31]=value
            rejected=False
            try:
                ctx.call("master:invalid_domain",lambda:codec.split(w,scale=scale,check=True))
            except ValueError:
                rejected=True
            report["domain_rejections"].append({"numel":count,"input":str(value),"rejected":rejected})
            if not rejected: raise AssertionError("S1 overflow/nonfinite was silently accepted")

    # A forced multi-chunk state with a1-element tail, repeated scale changes,
    # and one shared BF16 update per step. No NS/communication/momentum changes.
    count=2*codec.chunk_elements+1
    initial=torch.randn(count,dtype=torch.float32,device="npu:0")*.02
    scale=ctx.call("master:state_scale",lambda:choose_scale(initial))
    actual=ctx.call("master:state_init",lambda:codec.split(initial,scale=scale,check=True))
    reference=ctx.call("master:state_reference_init",lambda:split_reference(initial,scale))
    workspace=torch.empty(min(count,codec.chunk_elements),dtype=torch.float32,device="npu:0")
    pointers=(actual.q.data_ptr(),actual.rho.data_ptr())
    report["trajectory"]=[]
    for step in range(1,min(args.steps,20)+1):
        update=torch.randn(count,dtype=torch.bfloat16,device="npu:0")*.001
        factor=2. if step in (3,177) else (.5 if step in (7,311) else 1.)
        next_scale=reference.scale*factor if factor!=1. else reference.scale
        expected=ctx.call("master:state_reference",lambda:update_reference_(reference,update,
            lr=.02,adjusted_lr=.01,next_scale=next_scale))
        ctx.call("master:state_fused",lambda:codec.update_(actual,update,lr=.02,adjusted_lr=.01,
            next_scale=next_scale,workspace=workspace))
        if step<=3 or step%50==0 or step==min(args.steps,20):
            checks=compare("master:state",actual,reference)
            restored=ctx.call("master:state_merge",lambda:codec.merge(actual))
            expected_restored=ctx.call("master:state_merge_ref",lambda:merge_reference(reference))
            metrics=ctx.metrics("master:state_merge_equal",restored,expected_restored)
            amax=ctx.call("master:state_amax",lambda:bool(torch.equal(codec.amax(actual),expected.abs().amax())))
            if not metrics["equal"] or not metrics["finite"] or not amax:
                raise AssertionError("master trajectory/reconstruction/amax differs")
            if pointers!=(actual.q.data_ptr(),actual.rho.data_ptr()):
                raise AssertionError("in-place q/rho storage unexpectedly changed")
            report["trajectory"].append({"step":step,"state":checks,"merge":metrics,"amax_equal":amax})
            print("MASTER_STATE_PASS",step,flush=True)
    saved=ctx.call("master:checkpoint_clone",actual.state_dict)
    loaded=ctx.call("master:checkpoint_restore",lambda:codec.load_state_dict(saved))
    report["checkpoint"]=compare("master:checkpoint",loaded,actual)
    if loaded.version!=actual.version: raise AssertionError("checkpoint version changed")
    report["scaling_trajectories"]={}
    for mode in ("current","delayed"):
        torch.npu.manual_seed(20261118)
        actual=ctx.call("master:"+mode+":init",lambda:codec.split_current(initial,check=True))
        reference=ctx.call("master:"+mode+":reference_init",lambda:split_reference(initial,actual.scale))
        fp32_master=initial.clone()
        future_actual,future_reference=actual.scale,reference.scale
        work=torch.empty_like(initial) if mode=="current" else workspace
        rows=[]
        for step in range(1,args.steps+1):
            update=torch.randn(count,dtype=torch.bfloat16,device="npu:0")*.001
            ctx.call("master:"+mode+":fp32_master_update",lambda:fp32_master.mul_(.998).add_(update,alpha=-.01))
            if mode=="current":
                expected=ctx.call("master:current:reference",lambda:update_current_reference_(reference,update,lr=.02,adjusted_lr=.01))
                ctx.call("master:current:fused",lambda:codec.update_current_(actual,update,lr=.02,adjusted_lr=.01,workspace=work))
            else:
                expected=ctx.call("master:delayed:reference",lambda:update_reference_(reference,update,
                    lr=.02,adjusted_lr=.01,next_scale=future_reference))
                ctx.call("master:delayed:fused",lambda:codec.update_delayed_(actual,update,
                    lr=.02,adjusted_lr=.01,scale=future_actual,workspace=work))
                future_reference=ctx.call("master:delayed:future_reference",lambda:choose_scale(expected))
                future_actual=ctx.call("master:delayed:future_fused",lambda:codec.prepare_next_scale(actual))
            if step<=3 or step%50==0 or step==args.steps:
                checks=compare("master:"+mode+":state",actual,reference)
                if mode=="delayed":
                    next_check=ctx.metrics("master:delayed:future_equal",future_actual,future_reference)
                    if not next_check["equal"]: raise AssertionError("delayed future scale differs")
                restored=ctx.call("master:"+mode+":merge",lambda:codec.merge(actual))
                expected_restored=ctx.call("master:"+mode+":merge_reference",lambda:merge_reference(reference))
                merged=ctx.metrics("master:"+mode+":merge_equal",restored,expected_restored)
                if not merged["equal"] or not merged["finite"]: raise AssertionError(mode+" merge mismatch")
                fidelity=ctx.metrics("master:"+mode+":rho_vs_fp32",restored,fp32_master)
                q_only=ctx.call("master:"+mode+":q_only",lambda:decode_native(actual.q)/actual.scale)
                q_fidelity=ctx.metrics("master:"+mode+":q_only_vs_fp32",q_only,fp32_master)
                rows.append({"step":step,"state":checks,"merge":merged,
                    "rho_reconstruction_vs_fp32_master":fidelity,"q_only_snapshot_vs_fp32_master":q_fidelity})
                print("MASTER_SCALING_STATE_PASS",mode,step,flush=True)
        report["scaling_trajectories"][mode]=rows
    report["runtime"]=codec.report()
    report["trajectory_numel"]=count
    if not args.benchmark: return

    import torch_npu
    from .delayed_scaling import DelayedScaleSchedule
    codec=MasterCodec(device=torch.device("npu:0"),build_dir=args.build_dir,chunk_elements=args.chunk_elements)
    report["timing"]=[]
    for n in args.numels:
        w=torch.randn(n,dtype=torch.float32,device="npu:0")*.02
        scale=ctx.call("master:timing_scale",lambda:choose_scale(w))
        state=ctx.call("master:timing_init",lambda:codec.split(w,scale=scale,check=True))
        reference=clone(state)
        original=clone(state)
        native_initial=ctx.call("master:timing_fp32_reference",lambda:merge_reference(original))
        native_master=native_initial.clone()
        update=torch.randn(n,dtype=torch.bfloat16,device="npu:0")*.001
        workspace=torch.empty(min(n,args.chunk_elements),dtype=torch.float32,device="npu:0")
        out=torch.empty_like(w)
        sink=[None]
        def reset():
            for target in (state,reference):
                target.q.copy_(original.q);target.rho.copy_(original.rho)
                target.scale=original.scale;target.version=original.version
            native_master.copy_(native_initial)
        full_workspace=torch.empty_like(w)
        delayed_next=[scale,scale]
        def reference_delayed():
            updated=update_reference_(reference,update,lr=.02,adjusted_lr=.01,next_scale=scale)
            delayed_next[0]=choose_scale(updated)
            return updated
        def fused_delayed():
            codec.update_delayed_(state,update,lr=.02,adjusted_lr=.01,scale=scale,workspace=workspace)
            delayed_next[1]=codec.prepare_next_scale(state)
            return state
        def native_fp32_update(current,rows=False):
            native_master.mul_(.998).add_(update,alpha=-.01)
            target=choose_scale(native_master) if current else scale
            shaped=native_master.reshape(-1,2048) if rows else native_master.reshape(1,-1)
            return torch_npu.npu_quantize(shaped,target.reshape(1),None,
                                           torch_npu.hifloat8,axis=-1,div_mode=False)
        schedule10=ctx.call("master:timing_schedule10_init",lambda:DelayedScaleSchedule(codec,scale,
            name="timing.weight",interval=10,history_size=1,target_amax=15.,power_of_two=True))
        def fused_delayed_period10():
            codec.update_delayed_(state,update,lr=.02,adjusted_lr=.01,
                scale=schedule10.encoding_scale(),workspace=workspace)
            schedule10.observe_(state.partials)
            return state
        report.setdefault("large_accuracy",[])
        for mode in ("current","delayed"):
            print("MASTER_LARGE_ACCURACY_BEGIN",n,mode,flush=True)
            reset()
            if mode=="current":
                ctx.call("master:large_current_reference",lambda:update_current_reference_(reference,update,lr=.02,adjusted_lr=.01))
                ctx.call("master:large_current_fused",lambda:codec.update_current_(state,update,lr=.02,adjusted_lr=.01,workspace=full_workspace))
            else:
                ctx.call("master:large_delayed_reference",lambda:update_reference_(reference,update,lr=.02,adjusted_lr=.01,next_scale=scale))
                ctx.call("master:large_delayed_fused",lambda:codec.update_delayed_(state,update,lr=.02,adjusted_lr=.01,scale=scale,workspace=workspace))
            report["large_accuracy"].append({"numel":n,"mode":mode,"state":compare("master:large:"+mode,state,reference)})
            print("MASTER_LARGE_ACCURACY_PASS",n,mode,flush=True)
        if n%2048==0:
            reset()
            flat_q=ctx.call("master:fp32_control_flat",lambda:native_fp32_update(False))
            reset()
            rows_q=ctx.call("master:fp32_control_rows",lambda:native_fp32_update(False,True))
            equal=ctx.call("master:fp32_control_shape_bits",lambda:bool(torch.equal(flat_q.flatten(),rows_q.flatten())))
            if not equal: raise AssertionError("uniform static quantization changed with a view-only reshape")
            report.setdefault("native_quant_view_checks",[]).append({"numel":n,"equal":equal,"row_width":2048})
        arms={"split_delayed_reference":lambda:split_reference(w,scale),
              "split_delayed_native_fused":lambda:codec.split_delayed(w,scale=scale),
              "split_current_reference":lambda:split_reference(w,choose_scale(w)),
              "split_current_native_fused":lambda:codec.split_current(w),
              "merge_reference":lambda:merge_reference(original),
              "merge_fused":lambda:codec.merge(original,out=out),
              "update_current_reference":lambda:update_current_reference_(reference,update,lr=.02,adjusted_lr=.01),
              "update_current_native_fused":lambda:codec.update_current_(state,update,lr=.02,adjusted_lr=.01,workspace=full_workspace),
              "update_delayed_reference_with_next_scale":reference_delayed,
              "update_delayed_native_fused_with_next_scale":fused_delayed,
              "torch_fp32_master_update_static_native_quant":lambda:native_fp32_update(False),
              "torch_fp32_master_update_current_native_quant":lambda:native_fp32_update(True),
              "next_scale_from_tile_partials":lambda:codec.prepare_next_scale(state),
              "update_delayed_period10_native_fused":fused_delayed_period10}
        if n%2048==0:
            arms["torch_fp32_master_update_static_native_quant_rows2048"]=lambda:native_fp32_update(False,True)
            arms["torch_fp32_master_update_current_native_quant_rows2048"]=lambda:native_fp32_update(True,True)
        if not args.time_reference:
            arms={name:fn for name,fn in arms.items() if "reference" not in name}
        def measure(function):
            ctx.stream.synchronize()
            begin,end=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
            start=time.perf_counter_ns()
            begin.record(ctx.stream)
            sink[0]=function()
            end.record(ctx.stream);end.synchronize()
            return begin.elapsed_time(end)*1000.,(time.perf_counter_ns()-start)/1000.
        for round_id in range(args.rounds):
            data={key:{"npu":[],"wall":[]} for key in arms}
            order=list(arms)
            if round_id%2: order.reverse()
            for sample in range(args.warmup+args.samples):
                shift=sample%len(order)
                for name in order[shift:]+order[:shift]:
                    if sample==0: print("MASTER_TIMING_BEGIN",n,round_id,name,flush=True)
                    reset()  # before full256MiB flush, outside either timer
                    event,wall=ctx.call("master:timing:"+name,lambda:measure(arms[name]))
                    if sample>=args.warmup:
                        data[name]["npu"].append(event);data[name]["wall"].append(wall)
                if sample%10==0: print("MASTER_TIMING_PROGRESS",n,round_id,sample,flush=True)
            for name,values in data.items():
                row={"numel":n,"backend":name,"round":round_id,"samples_us":values["npu"],
                     "host_wall_samples_us":values["wall"],"mean_us":statistics.mean(values["npu"]),
                     "host_wall_mean_us":statistics.mean(values["wall"]),
                     "native_quantization_included":not name.startswith(("merge","next_scale")),
                     "state_bytes":n*5+4 if name.startswith("torch_fp32_master") else original.storage_bytes(),
                     "storage_note":"FP32 master+reusable forward q" if name.startswith("torch_fp32_master") else "q and rho; q reused for forward",
                     "workspace_bytes":full_workspace.numel()*4 if name=="update_current_native_fused" else
                                       workspace.numel()*4 if name.startswith("update_delayed") and "native_fused" in name else 0,
                     "control":"same physical card; Torch FP32 rows are eager controls, not a claim of fastest possible B1"}
                row["margin_search_included"]=False
                report["timing"].append(row)
                print("MASTER_TIMING",n,name,round_id,row["mean_us"],flush=True)
    report["timing_runtime"]=codec.report()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--physical-card",type=int,required=True)
    p.add_argument("--build-dir",required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--steps",type=int,default=2000)
    p.add_argument("--chunk-elements",type=int,default=2**24)
    p.add_argument("--benchmark",action="store_true")
    p.add_argument("--time-reference",action="store_true",help="also time the slow eager rho/gap numerical oracle")
    p.add_argument("--numels",type=int,nargs="+",default=[62914560,125829120])
    p.add_argument("--samples",type=int,default=31)
    p.add_argument("--warmup",type=int,default=10)
    p.add_argument("--rounds",type=int,default=3)
    args=p.parse_args()
    if args.physical_card<=0 or args.steps<1 or args.samples<1 or args.rounds<1:
        p.error("nonzero physical card, positive steps/samples/rounds required")
    if args.benchmark and args.steps<500: p.error("timing requires at least500 continuous state steps")
    args.output=args.output.resolve()
    if args.output.exists() and any(args.output.iterdir()): p.error("use a new empty output directory")
    args.output.mkdir(parents=True,exist_ok=True)
    os.environ["ASCEND_RT_VISIBLE_DEVICES"]=str(args.physical_card)
    os.environ["ASCEND_DEVICE_ID"]="0"
    sources=[Path(__file__).with_name(name+".py") for name in ("master_kernels","master_codec","master_reference","master_validate","master_build","delayed_scaling","validate","hardware")]
    (args.output/"sources").mkdir()
    for path in sources: (args.output/"sources"/path.name).write_bytes(path.read_bytes())
    report={"complete":False,"hostname":socket.gethostname(),"args":dict(vars(args),output=str(args.output)),
            "scope":"native HiF8 master codec only; no whole-network loss or communication acceptance",
            "source_sha256":{str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}}
    ctx=None
    try:
        from .validate import NpuCalls
        ctx=NpuCalls(args.physical_card,args.output,1200)
        report["metadata"]=ctx.metadata
        exercise(ctx,args,report)
        report["complete"]=True
    except BaseException:
        report["error"]=traceback.format_exc()
        raise
    finally:
        if ctx:
            ctx.close()
            report.update(counts=dict(ctx.counts),monitors=ctx.monitors,interference_detected=ctx.dirty,
                flush_call_pairs_equal=all(v==ctx.counts.get(k[:-6]+":call",0) for k,v in ctx.counts.items() if k.endswith(":flush")))
            if ctx.dirty or not report["flush_call_pairs_equal"]: report["complete"]=False
        (args.output/"result.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    if not report["complete"]: raise SystemExit("INVALID_MASTER_RUN")
    print("MASTER_VALIDATION_COMPLETE_CURRENT_NPU_ONLY",args.output,flush=True)


if __name__=="__main__":
    main()
