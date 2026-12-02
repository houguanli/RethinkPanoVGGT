"""Runnable native-quantized fused master codec example; requires a built target library.

For existing training, copy the calls inside run(), using the framework's actual
weight device, BF16 NS update, scale schedule and q/scale publisher.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path


def run(ctx,args,report):
    import torch
    from hif8_muon_dropin.master_codec import MasterCodec,choose_scale
    from hif8_muon_dropin.delayed_scaling import DelayedScaleSchedule

    torch.npu.manual_seed(20261118)
    device=torch.device("npu:0")  # verified mapping to --physical-card by NpuCalls
    codec=MasterCodec(device=device,build_dir=args.build_dir,chunk_elements=8192)
    initial=torch.randn((257,128),dtype=torch.float32,device=device)*.02
    if args.scaling=="current":
        state=ctx.call("example:split_current",lambda:codec.split_current(initial,target_amax=15.,check=True))
        schedule=None
    else:
        scale=ctx.call("example:scale_calibration",lambda:choose_scale(initial,target_amax=15.))
        state=ctx.call("example:split_delayed",lambda:codec.split_delayed(initial,scale=scale,check=True))
        # Master format preserves power-of-two scales. Activations/gradients
        # use the paper's ordinary scale with power_of_two=False instead.
        schedule=ctx.call("example:schedule_init",lambda:DelayedScaleSchedule(codec,scale,
            name="example.weight",interval=args.interval,history_size=1,target_amax=15.,power_of_two=True))
    del initial  # the persistent master is q/rho/scale, not a hidden FP32 copy

    # One fused kernel reconstructs FP32 for an explicit consumer, when needed.
    restored=ctx.call("example:merge",lambda:codec.merge(state))
    assert restored.dtype==torch.float32
    del restored

    # One bounded workspace is reused across chunks/parameters on this stream.
    workspace=torch.empty(state.q.numel() if args.scaling=="current" else 8192,dtype=torch.float32,device=device)
    for step in range(args.steps):
        # In real Muon this is the original BF16 NS result after its routing.
        update=torch.randn(state.q.shape,dtype=torch.bfloat16,device=device)*.001
        def update_and_schedule():
            kwargs=dict(lr=.02,adjusted_lr=.02*.2*(257**.5),weight_decay=.1,workspace=workspace)
            if schedule is None:
                codec.update_current_(state,update,**kwargs)
            else:
                codec.update_delayed_(state,update,scale=schedule.encoding_scale(),**kwargs)
                schedule.observe_(state.partials)
        ctx.call("example:fused_update_and_scale_schedule",update_and_schedule)
    ctx.call("example:explicit_status_check",lambda:codec.assert_valid(state))

    # Save/restore the tuple without casting q/rho to model-weight dtype.
    ctx.call("example:save_checkpoint",lambda:torch.save({"master":state.state_dict(),
        "schedule":None if schedule is None else schedule.state_dict()},args.output/"master_state.pt"))
    checkpoint=torch.load(args.output/"master_state.pt",map_location="cpu",weights_only=True)
    restored=ctx.call("example:load_checkpoint",lambda:codec.load_state_dict(checkpoint["master"]))
    same=ctx.call("example:checkpoint_equal",lambda:bool(
        torch.equal(restored.q,state.q) and torch.equal(restored.rho,state.rho)
        and torch.equal(restored.scale,state.scale) and restored.version==state.version))
    if not same: raise AssertionError("checkpoint did not preserve q/rho/scale/version")
    if schedule is not None:
        loaded=ctx.call("example:load_scale_schedule",lambda:DelayedScaleSchedule.from_state_dict(codec,checkpoint["schedule"]))
        same=ctx.call("example:schedule_checkpoint_equal",lambda:bool(
            torch.equal(loaded.history,schedule.history) and torch.equal(loaded.pending_scale,schedule.pending_scale)
            and loaded.cursor==schedule.cursor and loaded.observations==schedule.observations))
        if not same: raise AssertionError("checkpoint did not preserve delayed scale/history")
    report.update(runtime=codec.report(),checkpoint_equal=same,version=state.version,
        scaling=args.scaling,interval=args.interval,
        storage_bytes=state.storage_bytes(),workspace_bytes=workspace.numel()*workspace.element_size(),
        q_dtype=str(state.q.dtype),rho_dtype=str(state.rho.dtype),scale_dtype=str(state.scale.dtype))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--physical-card",type=int,required=True)
    p.add_argument("--build-dir",default=None)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--steps",type=int,default=10)
    p.add_argument("--scaling",choices=("current","delayed"),default="delayed")
    p.add_argument("--interval",type=int,default=10)
    args=p.parse_args()
    if args.physical_card<=0 or args.steps<1 or args.interval<1: p.error("use an allowed nonzero physical card and positive steps/interval")
    args.output=args.output.resolve()
    if args.output.exists() and any(args.output.iterdir()): p.error("use a new empty output directory")
    args.output.mkdir(parents=True,exist_ok=True)
    os.environ["ASCEND_RT_VISIBLE_DEVICES"]=str(args.physical_card)
    os.environ["ASCEND_DEVICE_ID"]="0"
    from hif8_muon_dropin.validate import NpuCalls
    import hif8_muon_dropin.master_codec as master_module
    ctx=NpuCalls(args.physical_card,args.output,1200)
    report={"complete":False,"metadata":ctx.metadata,"scope":"standalone codec example, not whole-network training"}
    sources=[Path(__file__)]+[Path(master_module.__file__).with_name(name+".py") for name in
        ("master_codec","master_kernels","master_build","delayed_scaling")]
    report["source_sha256"]={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
    try:
        run(ctx,args,report)
        report["complete"]=True
    finally:
        ctx.close()
        report.update(counts=dict(ctx.counts),monitors=ctx.monitors,interference_detected=ctx.dirty,
            flush_call_pairs_equal=all(v==ctx.counts.get(k[:-6]+":call",0) for k,v in ctx.counts.items() if k.endswith(":flush")))
        if ctx.dirty or not report["flush_call_pairs_equal"]: report["complete"]=False
        (args.output/"result.json").write_text(json.dumps(report,indent=2)+"\n")
    if not report["complete"]: raise SystemExit("INVALID_MASTER_EXAMPLE")
    print("FUSED_MASTER_EXAMPLE_COMPLETE",json.dumps(report["runtime"],ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
