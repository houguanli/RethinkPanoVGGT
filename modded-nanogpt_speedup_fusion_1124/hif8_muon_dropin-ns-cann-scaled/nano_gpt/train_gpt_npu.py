#!/usr/bin/env python3
"""Standalone Ascend CANN/TorchNPU port of modded-nanogpt Track 3 #36.

Modes:
 - smoke: small SYNTHETIC token data (only verifies NPU integration)
 - baseline: official-like GPT architecture, FineWeb validation protocol.

Real benchmark claims are ONLY valid for baseline + official FineWeb data,
matching hyperparameters and controlled training runs. This is a user-adapted
NPU port, not an already verified reproduction of the original CUDA baseline.
"""
import argparse
import contextlib
import csv
import glob
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.optim import AdamW

if __package__:
    from .data_npu import TokenShards
    from .model import GPT, initialize_like_track3
    from .muon_npu import MuonNPU
else:
    from data_npu import TokenShards
    from model import GPT, initialize_like_track3
    from muon_npu import MuonNPU



# PanGu-style compact experiment log. Writes only to NANOGPT_LOG_FILE (rank 0).
# Unavailable metrics such as MTP loss, MFU and grad norm are deliberately omitted.
def _fmt_fp32_metric(value):
    import struct
    x = float(value)
    return f"{x:.6E} (0x{struct.pack('<f', x).hex()})"


def _write_compact_log(fields, prefix):
    path = os.environ.get("NANOGPT_LOG_FILE")
    if not path:
        return
    from datetime import datetime
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{now}] {prefix} | " + " | ".join(fields) + " |\n"
    with open(path, "a", encoding="utf-8") as f:
        f.write(line)


def _write_run_config(a, ws):
    # All argparse defaults after determine_settings(), including MBS and seed.
    config = dict(vars(a))
    config["world_size"] = ws
    fields = [f"{k}: {v}" for k, v in config.items()]
    _write_compact_log(fields, "run config")


def _write_train_step(a, step, loss, step_ms, muon, muon_bytes, optimizer_ms):
    seqs_per_step = a.global_batch_tokens // a.seq_len
    fields = [
        f"consumed tokens per iteration: {a.global_batch_tokens}",
        f"consumed train samples: {step * seqs_per_step:12d}",
        # This is Muon's current learning rate; AdamW has separate group LRs.
        f"learning rate: {muon.param_groups[0]['lr']:.6E}",
        f"global batch size: {seqs_per_step:5d}",
        f"device: {a.device}",
    ]
    if step_ms > 0:
        billions_per_day = a.global_batch_tokens * 86_400 / (step_ms / 1000) / 1e9
        fields.append(f"throughput: {billions_per_day:.1f}B tokens/Day")
    fields += [
        f"elapsed time per iteration (ms): {step_ms:.1f}",
        f"lm loss: {_fmt_fp32_metric(loss)}",
        f"muon state (MiB): {muon_bytes / (1024**2):.2f}",
    ]
    q_rel = getattr(muon, 'last_quant_rel_l2', None)
    if q_rel is not None:
        try:
            import math
            if math.isfinite(float(q_rel)):
                fields.append(f"quant rel L2: {float(q_rel):.6E}")
        except (TypeError, ValueError):
            pass
    if optimizer_ms is not None:
        fields.append(f"optimizer step (ms): {optimizer_ms:.1f}")
    _write_compact_log(fields, f"iteration {step:8d}/{a.train_steps:8d}")


def _write_val_step(a, step, val_loss):
    _write_compact_log(
        [f"validation loss: {_fmt_fp32_metric(val_loss)}"],
        f"iteration {step:8d}/{a.train_steps:8d}",
    )


def argparser():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="", help="JSON defaults; explicit CLI arguments override them")
    p.add_argument("--mode", choices=["smoke", "baseline"], default="smoke")
    p.add_argument("--device", choices=["npu", "cpu"], default="npu")
    p.add_argument("--attention-backend", choices=["auto", "math"], default="auto",
                   help="auto keeps original SDPA; math explicitly selects ATen math for diagnostics")
    p.add_argument("--state", choices=["fp32", "hif8"], default="fp32")
    p.add_argument("--companding", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--gamma", type=float, default=2.0)
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--muon-backend", choices=["native", "fused"], default="native")
    p.add_argument("--fused-build-dir", default="", help="target-local nanoGPT fusion build, not a PanGu build")
    p.add_argument("--fused-fallback", choices=["error", "native"], default="error")
    p.add_argument("--companding-impl", choices=["pow", "cube_lut", "code256_int32"], default=None)
    p.add_argument("--muon-m", dest="dst_type_max", type=float, default=15., help="native HiF8 dst_type_max")
    p.add_argument("--warmup-steps", type=int, default=0)
    p.add_argument("--train-steps", type=int, default=None)
    p.add_argument("--val-every", type=int, default=None)
    p.add_argument("--val-tokens", type=int, default=None)
    p.add_argument("--global-batch-tokens", type=int, default=None)
    p.add_argument("--micro-batch-size", type=int, default=None, help="sequences per GPU microbatch")
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--vocab-size", type=int, default=None)
    p.add_argument("--layers", type=int, default=None)
    p.add_argument("--dim", type=int, default=None)
    p.add_argument("--head-dim", type=int, default=None)
    p.add_argument("--train-glob", default="../data/fineweb10B/fineweb_train_*.bin")
    p.add_argument("--val-glob", default="../data/fineweb10B/fineweb_val_*.bin")
    p.add_argument("--out", default="logs/npu_run")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--save-at", type=int, default=0, help="save model, AdamW and rank-sharded Muon state at specified step")
    p.add_argument("--resume-from", default="", help="checkpoint directory containing common.pt and rankN.pt")
    p.add_argument("--stop-after-save", action="store_true")
    p.add_argument("--log-every", type=int, default=1)
    p.add_argument("--quant-diag-every", type=int, default=100, help="sample native HiF8 roundtrip Rel-L2 once per N steps (0 disables)")
    p.add_argument("--profile-optim", action="store_true", help="synchronize NPU around optimizer.step for honest timing")
    return p


def parse_args(argv=None):
    parser = argparser()
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument("--config", default="")
    config_path = selector.parse_known_args(argv)[0].config
    if config_path:
        defaults = json.loads(Path(config_path).read_text())
        if not isinstance(defaults, dict):
            parser.error("config must be a JSON object")
        allowed = {action.dest for action in parser._actions} - {"help", "config"}
        if defaults.keys() - allowed:
            parser.error("unknown config keys: " + ", ".join(sorted(defaults.keys() - allowed)))
        for action in parser._actions:
            if action.dest not in defaults:
                continue
            value = defaults[action.dest]
            if isinstance(action, argparse.BooleanOptionalAction) or isinstance(action, argparse._StoreTrueAction):
                if not isinstance(value, bool):
                    parser.error(f"config {action.dest} must be a JSON boolean")
            if action.choices and value is not None and value not in action.choices:
                parser.error(f"invalid config value for {action.dest}: {value!r}")
            if action.type is int and value is not None and (isinstance(value, bool) or not isinstance(value, int)):
                parser.error(f"config {action.dest} must be an integer")
            if action.type is float and value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
                parser.error(f"config {action.dest} must be numeric")
        parser.set_defaults(**defaults)
    return parser.parse_args(argv)


def setup_dist(device_type):
    ws = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if device_type == "npu":
        import torch_npu  # noqa: F401 - registers npu ops
        if not torch.npu.is_available():
            raise RuntimeError("torch.npu is not available: verify CANN / torch_npu versions")
        torch.npu.set_device(local_rank)
        device = torch.device("npu", local_rank)
        backend = "hccl"
    else:
        device = torch.device("cpu")
        backend = "gloo"
    if ws > 1:
        dist.init_process_group(backend=backend, init_method="env://")
    return rank, ws, device


def barrier():
    if dist.is_initialized():
        dist.barrier()


def sync_device(device):
    if device.type == "npu":
        torch.npu.synchronize(device)


def determine_settings(a, ws):
    smoke = a.mode == "smoke"
    defaults = dict(
        train_steps=4 if smoke else 3250,
        val_every=1 if smoke else 125,
        val_tokens=1024 if smoke else 20 * 524288,
        global_batch_tokens=1024 if smoke else 8 * 64 * 1024,
        micro_batch_size=2 if smoke else 8,
        seq_len=64 if smoke else 1024,
        vocab_size=1024 if smoke else 50304,
        layers=2 if smoke else 12,
        dim=128 if smoke else 768,
        head_dim=64 if smoke else 128,
    )
    for k, v in defaults.items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    if a.mode == "baseline" and (a.vocab_size != 50304 or a.layers != 12 or a.dim != 768 or a.head_dim != 128 or a.seq_len != 1024 or a.global_batch_tokens != 524288):
        raise ValueError("baseline mode must preserve official Track 3 architecture/token budget; use --mode smoke for shape experiments")
    if a.global_batch_tokens % (ws * a.seq_len) != 0 or a.val_tokens % (ws * a.seq_len) != 0:
        raise ValueError("global-batch-tokens and val-tokens must be multiples of world_size*seq_len")
    if (a.global_batch_tokens // (ws * a.seq_len)) % a.micro_batch_size or (a.val_tokens // (ws * a.seq_len)) % a.micro_batch_size:
        raise ValueError("micro-batch-size must divide local train and validation sequence counts")
    if a.companding and a.state != "hif8":
        raise ValueError("Companding is only meaningful with --state hif8")
    if a.mode == "baseline" and a.val_tokens != 20 * 524288:
        raise ValueError("Official validation must use 10,485,760 tokens")
    if a.resume_from and a.seed < 0:
        raise ValueError("Seed must be specified")
    return a


def create_optimizers(model, args):
    adam = AdamW([
        dict(params=[model.embed.weight], lr=.7),
        dict(params=[model.proj.weight], lr=.004),
        dict(params=[p for p in model.parameters() if p.ndim < 2], lr=.015),
    ], betas=(.8, .95), eps=1e-10, weight_decay=.001, fused=False, foreach=False)
    muon = MuonNPU([p for p in model.blocks.parameters() if p.ndim >= 2],
                   lr=.025, weight_decay=.05, mu=.95,
                   state_mode=args.state, group_size=args.group_size,
                   companding=args.companding, gamma=args.gamma,
                   warmup_steps=args.warmup_steps, quant_diag_every=args.quant_diag_every,
                   backend=args.muon_backend, fused_build_dir=args.fused_build_dir,
                   fused_fallback=args.fused_fallback, dst_type_max=args.dst_type_max,
                   companding_impl=args.companding_impl)
    covered = {id(p) for opt in (adam, muon) for group in opt.param_groups for p in group["params"]}
    all_params = {id(p) for p in model.parameters()}
    if covered != all_params:
        raise RuntimeError(f"Optimizer coverage mismatch: {len(covered)} vs {len(all_params)}")
    for opt in (adam, muon):
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]
    return adam, muon


def schedule(step, total, opts, cooldown=.7):
    progress = step / total
    eta = 1.0 if progress < 1 - cooldown else (1 - progress) / cooldown
    for opt in opts:
        for group in opt.param_groups:
            group["lr"] = group["initial_lr"] * eta


def init_broadcast(model, ws):
    if ws > 1:
        for p in model.parameters():
            dist.broadcast(p.data, src=0)
        for b in model.buffers():
            dist.broadcast(b.data, src=0)


def grad_all_reduce(model, ws):
    # Track 3 sums (not averages) unnormalized loss gradients; preserve this.
    for name, p in model.named_parameters():
        if p.grad is None:
            raise RuntimeError(f"Missing gradient {name}")
        if ws > 1:
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)


def global_muon_state_bytes(muon, device, ws):
    value = torch.tensor([muon.persistent_bytes()], device=device, dtype=torch.int64)
    if ws > 1:
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
    return int(value.item())


def local_peak_allocated(device):
    if device.type != "npu":
        return 0
    try:
        return int(torch.npu.max_memory_allocated(device))
    except Exception:
        return -1


def save_ckpt(root: Path, step, rank, ws, model, adam, muon, train_loader, args):
    root.mkdir(parents=True, exist_ok=True)
    barrier()
    # Muon momentum is rank-sharded: ALL ranks must save their individual state.
    torch.save(dict(step=step, world_size=ws, muon=muon.state_dict(), data=train_loader.state_dict(),
                    cpu_rng=torch.get_rng_state(),
                    npu_rng=(torch.npu.get_rng_state() if args.device == "npu" else None)),
               root / f"rank{rank}.pt")
    if rank == 0:
        torch.save(dict(step=step, world_size=ws, model=model.state_dict(), adam=adam.state_dict(),
                        settings={k: v for k, v in vars(args).items() if k not in ("out", "state", "companding", "gamma", "group_size", "warmup_steps", "resume_from", "save_at", "stop_after_save", "muon_backend", "fused_build_dir", "fused_fallback", "dst_type_max", "companding_impl", "config")} ),
                   root / "common.pt")
    barrier()


def load_ckpt(root: Path, rank, args, model, adam, muon, train_loader, device):
    shared = torch.load(root / "common.pt", map_location="cpu", weights_only=False)
    local = torch.load(root / f"rank{rank}.pt", map_location="cpu", weights_only=False)
    if int(shared["step"]) != int(local["step"]):
        raise ValueError("Inconsistent resume checkpoint")
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    if shared.get("world_size", world_size) != world_size or local.get("world_size", world_size) != world_size:
        raise ValueError("rank-sharded checkpoint requires the original world size")
    for k in ("mode", "global_batch_tokens", "seq_len", "vocab_size", "layers", "dim", "head_dim", "seed", "train_steps"):
        if shared["settings"].get(k) != getattr(args, k):
            raise ValueError(f"Checkpoint mismatch for {k}: {shared['settings'].get(k)} != {getattr(args,k)}")
    model.load_state_dict(shared["model"])
    adam.load_state_dict(shared["adam"])
    muon.load_state_dict(local["muon"])
    # Optimizer hyperparameters must restore original initial_lr for exact resume.
    for opt in (adam, muon):
        for g in opt.param_groups:
            g["initial_lr"] = g.get("initial_lr", g["lr"])
    if args.state == "hif8":
        # The optimizer loader validates compressed codec metadata and preserves
        # payload dtypes. Same-codec native/fused continuation is supported.
        if local["step"] >= args.warmup_steps:
            muon.quantize_loaded_fp32_state()
    train_loader.load_state_dict(local["data"])
    torch.set_rng_state(local["cpu_rng"])
    if device.type == "npu" and local["npu_rng"] is not None:
        torch.npu.set_rng_state(local["npu_rng"])
    return int(shared["step"])


def evaluate(model, val_loader, args, device, ws):
    model.eval()
    # Every eval starts from identical first validation shard position.
    val_loader.load_state_dict(dict(file_index=0, pos=0))
    local_sequences = args.val_tokens // (ws * args.seq_len)
    batches = local_sequences // args.micro_batch_size
    loss = torch.zeros((), device=device, dtype=torch.float32)
    with torch.no_grad():
        # Data loader reads a full validation chunk per rank once, then we slice.
        x, y = val_loader.next_batch()
        for i in range(batches):
            lo = i * args.micro_batch_size
            hi = lo + args.micro_batch_size
            loss += model(x[lo:hi], y[lo:hi]).float()
    if ws > 1:
        dist.all_reduce(loss, op=dist.ReduceOp.SUM)
    result = float((loss / args.val_tokens).item())
    model.train()
    return result


def train(a):
    rank, ws, device = setup_dist(a.device)
    a = determine_settings(a, ws)
    random.seed(a.seed + rank)
    np.random.seed(a.seed + rank)
    torch.manual_seed(a.seed + rank)
    if device.type == "npu":
        torch.npu.manual_seed(a.seed + rank)
    out = Path(a.out).absolute()
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        (out / "resolved_config.json").write_text(json.dumps(vars(a), indent=2) + "\n")
        print("[FULL_CONFIG]", json.dumps(vars(a)), flush=True)
        with (out / "settings.json").open("w") as f:
            json.dump(dict(vars(a), world_size=ws, torch_version=torch.__version__,
                           torch_npu_version=(__import__("torch_npu").__version__ if device.type=="npu" else "not installed")), f, ensure_ascii=False, indent=2)
        print(f"RUN_DIR={out} world_size={ws} device={device} mode={a.mode} state={a.state}", flush=True)
        _write_run_config(a, ws)
    barrier()
    if a.mode == "baseline":
        # Fail fast if data not present. These are NOT included in the zip.
        if not glob.glob(a.train_glob) or not glob.glob(a.val_glob):
            raise FileNotFoundError("Missing FineWeb shards; set --train-glob and --val-glob. See nano_gpt/README.md")
    train_loader = TokenShards(a.train_glob, global_tokens=a.global_batch_tokens, rank=rank, world_size=ws,
                               seq_len=a.seq_len, device=device, synthetic=(a.mode=="smoke"), vocab_size=a.vocab_size, seed=a.seed+2345,
                               one_pass=(a.mode=="baseline"))
    val_loader = TokenShards(a.val_glob, global_tokens=a.val_tokens, rank=rank, world_size=ws,
                             seq_len=a.seq_len, device=device, synthetic=(a.mode=="smoke"), vocab_size=a.vocab_size, seed=a.seed+999)
    model = GPT(vocab_size=a.vocab_size, num_layers=a.layers, model_dim=a.dim, head_dim=a.head_dim).to(device)
    initialize_like_track3(model)
    init_broadcast(model, ws)
    adam, muon = create_optimizers(model, a)
    # Layer names are diagnostic metadata, not model or optimizer state.
    muon.diag_names = {id(p): name for name, p in model.named_parameters()}
    if a.state == "hif8":
        if device.type != "npu":
            raise RuntimeError("Genuine native HiFloat8 requires Ascend NPU; CPU smoke can only run FP32")
        if __package__:
            from .hif8_codec import quantize_hif8_momentum, dequantize_hif8_momentum
        else:
            from hif8_codec import quantize_hif8_momentum, dequantize_hif8_momentum
        # Fixed probe: do not consume RNG differently from the FP32 branch.
        probe = torch.linspace(-.02, .02, a.group_size, dtype=torch.float32, device=device).reshape(1, -1)
        q, sc = quantize_hif8_momentum(probe, group_size=a.group_size,
                                       companding=a.companding, gamma=a.gamma,
                                       dst_type_max=a.dst_type_max, implementation=muon.companding_impl)
        restored = dequantize_hif8_momentum(q, sc, probe.shape,
                                            companding=a.companding, gamma=a.gamma,
                                            implementation=muon.companding_impl)
        if not torch.isfinite(restored).all().item() or q.dtype != torch.uint8:
            raise RuntimeError("Native HiFloat8 preflight failed")
        if rank == 0:
            print(f"[HiF8 PREFLIGHT] q={q.dtype} scale={sc.dtype} rel_l2={((restored-probe).norm()/probe.norm()).item():.5f}", flush=True)
    model_params = sum(p.numel() for p in model.parameters())
    muon_params = sum(p.numel() for g in muon.param_groups for p in g["params"])
    start_step = load_ckpt(Path(a.resume_from), rank, a, model, adam, muon, train_loader, device) if a.resume_from else 0
    if rank == 0:
        print(f"total_params={model_params:,} muon_params={muon_params:,} local_microbatch={a.micro_batch_size} global_batch_tokens={a.global_batch_tokens:,} start_step={start_step}", flush=True)
        metrics = out / "metrics.csv"
        with metrics.open("w", newline="") as f:
            csv.writer(f).writerow(["step", "tokens_seen", "train_loss", "val_loss", "step_ms", "global_muon_state_bytes", "peak_local_allocated_bytes", "quant_rel_l2", "optimizer_step_ms"])
    barrier()
    start = time.perf_counter()
    train_loss = float("nan")
    for step in range(start_step, a.train_steps + 1):
        eval_interval = (25 if a.mode == "baseline" and a.val_every == 125 and step / a.train_steps >= .9
                         else a.val_every)
        if step == a.train_steps or (step % eval_interval == 0):
            sync_device(device)
            v = evaluate(model, val_loader, a, device, ws)
            mbytes = global_muon_state_bytes(muon, device, ws)
            if rank == 0:
                print(f"[VAL] step={step} val_loss={v:.6f} elapsed_s={time.perf_counter()-start:.1f}", flush=True)
                _write_val_step(a, step, v)
                with (out / "metrics.csv").open("a", newline="") as f:
                    csv.writer(f).writerow([step, step * a.global_batch_tokens, "", v, "", mbytes, local_peak_allocated(device), "", ""])
        if step == a.train_steps:
            break
        tick = time.perf_counter()
        inputs, targets = train_loader.next_batch()
        if len(inputs) % a.micro_batch_size:
            raise RuntimeError("Incorrect number of microbatches")
        local_loss_sum = torch.zeros((), device=device, dtype=torch.float32)
        for i in range(0, len(inputs), a.micro_batch_size):
            loss = model(inputs[i:i+a.micro_batch_size], targets[i:i+a.micro_batch_size])
            loss.backward()
            local_loss_sum += loss.detach()
        grad_all_reduce(model, ws)
        schedule(step, a.train_steps, (adam, muon))
        if a.profile_optim:
            sync_device(device)
            optim_tick = time.perf_counter()
        adam.step()
        muon.step(step_index=step+1)
        if a.profile_optim:
            sync_device(device)
            optimizer_ms = 1000 * (time.perf_counter() - optim_tick)
        else:
            optimizer_ms = None
        model.zero_grad(set_to_none=True)
        if (step+1) % a.log_every == 0 or step == start_step:
            sync_device(device)
            l = local_loss_sum.detach().clone()
            if ws > 1:
                dist.all_reduce(l, op=dist.ReduceOp.SUM)
            train_loss = float((l / a.global_batch_tokens).item())
            dt_ms = 1000 * (time.perf_counter() - tick)
            mbytes = global_muon_state_bytes(muon, device, ws)
            if rank == 0:
                row = [step+1, (step+1)*a.global_batch_tokens, train_loss, "", round(dt_ms, 3), mbytes, local_peak_allocated(device), muon.last_quant_rel_l2, optimizer_ms]
                print(f"[TRAIN] step={step+1} loss={train_loss:.6f} dt_ms={dt_ms:.1f} global_state_MiB={mbytes/2**20:.2f} q_rel={muon.last_quant_rel_l2} optim_ms={optimizer_ms}", flush=True)
                _write_train_step(a, step+1, train_loss, dt_ms, muon, mbytes, optimizer_ms)
                with (out / "metrics.csv").open("a", newline="") as f:
                    csv.writer(f).writerow(row)
        if a.save_at and (step+1) == a.save_at:
            save_ckpt(out / "checkpoints" / f"step_{step+1}", step+1, rank, ws, model, adam, muon, train_loader, a)
            if rank == 0:
                print(f"[CKPT] saved at step {step+1}", flush=True)
            if a.stop_after_save:
                break
        # Early stop WITHOUT changing a.train_steps: LR schedule and
        # checkpoint train_steps compatibility remain unchanged.
        stop_at = int(os.environ.get("MUON_MECH_STOP_AT", "0"))
        if stop_at > 0 and step + 1 >= stop_at:
            # V2 final validation at diagnostic stop (does not affect model updates).
            if os.environ.get('MUON_MECH_FINAL_VAL', '1') == '1':
                sync_device(device)
                v = evaluate(model, val_loader, a, device, ws)
                mbytes = global_muon_state_bytes(muon, device, ws)
                if rank == 0:
                    print(f"[VAL] step={step+1} val_loss={v:.6f} diagnostic_final=1", flush=True)
                    _write_val_step(a, step+1, v)
                    with (out / "metrics.csv").open("a", newline="") as f:
                        csv.writer(f).writerow([step+1, (step+1)*a.global_batch_tokens, "", v, "", mbytes, local_peak_allocated(device), "", ""])
            if rank == 0:
                print(f"[MUON_MECH] diagnostic stop at completed step={step+1}", flush=True)
            break
    barrier()
    report = dict(muon.runtime_report(), rank=rank, world_size=ws)
    (out / f"muon_runtime_rank{rank}.json").write_text(json.dumps(report, indent=2) + "\n")
    if rank == 0:
        (out / "muon_runtime.json").write_text(json.dumps(report, indent=2) + "\n")
        print("[MUON_RUNTIME]", json.dumps(report), flush=True)
        print(f"[DONE] elapsed_s={time.perf_counter()-start:.1f} output={out}", flush=True)
    if dist.is_initialized():
        dist.destroy_process_group()


def main():
    if __package__:
        from .attention import attention_context
    else:
        from attention import attention_context
    args = parse_args()
    with attention_context(args.attention_backend):
        train(args)


if __name__ == "__main__":
    main()
