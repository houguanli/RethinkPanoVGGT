"""Same-card NPU bit-pattern comparison against a saved pre-optimization merge.

Without --baseline, write NPU-computed expected bits as JSON. With --baseline,
load those bits unchanged to NPU and compare there. CPU only transports bytes.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--physical-card",type=int,required=True)
    p.add_argument("--build-dir",required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--baseline",type=Path)
    args=p.parse_args()
    if args.physical_card<=0: p.error("physical card0 is prohibited")
    if args.output.exists() and any(args.output.iterdir()): p.error("use a new output directory")
    args.output.mkdir(parents=True,exist_ok=True)
    os.environ["ASCEND_RT_VISIBLE_DEVICES"]=str(args.physical_card)
    os.environ["ASCEND_DEVICE_ID"]="0"
    import torch
    from hif8_muon_dropin.master_codec import MasterCodec,MasterState,TILE
    from hif8_muon_dropin.master_reference import decode_native
    from hif8_muon_dropin.validate import NpuCalls
    import hif8_muon_dropin.master_codec as master_module
    ctx=NpuCalls(args.physical_card,args.output,1200)
    report={"complete":False,"metadata":ctx.metadata,"cases":[],
            "kernel_sha256":hashlib.sha256(Path(master_module.__file__).with_name("master_kernels.py").read_bytes()).hexdigest()}
    try:
        codec=MasterCodec(device=torch.device("npu:0"),build_dir=args.build_dir)
        if args.baseline:
            payload=json.loads(args.baseline.read_text())
            if payload["physical_card"]!=args.physical_card: raise ValueError("baseline and candidate must use the same physical card")
            q=torch.tensor(payload["q"],dtype=torch.uint8,device="npu:0")
            rho=torch.tensor(payload["rho"],dtype=torch.int16,device="npu:0")
        else:
            def inputs():
                codes=torch.arange(256,dtype=torch.int32,device="npu:0").to(torch.uint8)
                codes=codes[torch.isfinite(decode_native(codes))]
                q=torch.stack((codes,codes,codes),dim=1).flatten()
                rho=torch.tensor([-32768,0,32767],dtype=torch.int16,device="npu:0").repeat(codes.numel())
                return q,rho
            q,rho=ctx.call("edges:inputs",inputs)
            payload={"format":"master-scale-edges-v1","physical_card":args.physical_card,
                     "metadata":ctx.metadata,"kernel_sha256":report["kernel_sha256"],
                     "q":q.cpu().tolist(),"rho":rho.cpu().tolist(),
                     "rows":[{"scale_exponent":x} for x in (-126,-64,-1,0,1,64,126,127)]}
        partials=torch.zeros(((q.numel()+TILE-1)//TILE,8),dtype=torch.float32,device="npu:0")
        for row in payload["rows"]:
            scale=torch.tensor([(127+row["scale_exponent"])<<23],dtype=torch.int32,device="npu:0").view(torch.float32)
            state=MasterState(q,rho,scale,partials)
            actual=ctx.call("edges:merge",lambda:codec.merge(state))
            if args.baseline:
                expected=torch.tensor(row["expected_bits"],dtype=torch.int32,device="npu:0")
                equal=ctx.call("edges:compare_bits",lambda:bool(torch.equal(actual.view(torch.int32),expected)))
            else:
                row["expected_bits"]=actual.view(torch.int32).cpu().tolist()
                equal=True
            diagnostic=ctx.call("edges:diagnostic",lambda:{"finite":int(torch.isfinite(actual).sum().item()),
                "subnormal":int(((actual!=0)&(actual.abs()<torch.finfo(torch.float32).tiny)).sum().item())})
            report["cases"].append(dict(scale_exponent=row["scale_exponent"],equal=equal,numel=q.numel(),**diagnostic))
            if not equal: raise AssertionError("merge bits changed at scale exponent"+str(row["scale_exponent"]))
        if not args.baseline:
            (args.output/"baseline_bits.json").write_text(json.dumps(payload,indent=2)+"\n")
        else:
            report["baseline_sha256"]=hashlib.sha256(args.baseline.read_bytes()).hexdigest()
        report["complete"]=True
    finally:
        ctx.close()
        report.update(counts=dict(ctx.counts),interference_detected=ctx.dirty,monitors=ctx.monitors,
            flush_call_pairs_equal=all(v==ctx.counts.get(k[:-6]+":call",0) for k,v in ctx.counts.items() if k.endswith(":flush")))
        if ctx.dirty or not report["flush_call_pairs_equal"]: report["complete"]=False
        (args.output/"result.json").write_text(json.dumps(report,indent=2)+"\n")
    if not report["complete"]: raise SystemExit("INVALID_SCALE_EDGE_RUN")
    print("MASTER_SCALE_EDGE_PASS",report["cases"],flush=True)


if __name__=="__main__": main()
