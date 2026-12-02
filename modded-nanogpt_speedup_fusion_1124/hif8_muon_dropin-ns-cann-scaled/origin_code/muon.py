# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.

from typing import Callable, Tuple, Dict, List, Optional
import logging
import os
import time
import torch
import math
import numpy as np
from collections import defaultdict
import torch.distributed as dist
from PanGu.training.global_vars import get_args
from PanGu.utils.core_utils import to_local_if_dtensor
from PanGu.monitor.logger import log_single_rank
from PanGu.optimizer.optimizer import zeros_like_state
from hif8_muon_dropin import MuonRuntime, OptimizerStateMixin

try:
    from PanGu.hyper_parallel import DTensor, Shard
    HAVE_DTENSOR = True
except ImportError:
    HAVE_DTENSOR = False


# # copy from https://github.com/KellerJordan/Muon/tree/master
# import torch_npu
# @torch.compile(options={"npu_backend": "ascendc"})
def zeropower_via_newtonschulz5(
    G: torch.Tensor,
    steps: int,
    scaled_add_matmul: Optional[Callable[..., torch.Tensor]] = None,
) -> torch.Tensor:
    """
    Matrix orthogonalization using Newton-Schulz iteration (matrix zeroth power).
    Derived from optimized iterative coefficients for numerical stability and convergence.

    Args:
        G: Input matrix/tensor to orthogonalize
        steps: Number of Newton-Schulz iteration steps to run
        scaled_add_matmul: Optional validated PanGu scale-add matmul callable

    Returns:
        Orthogonalized tensor with the same shape as input
    """
    X = G
    transposed = G.size(-2) > G.size(-1)
    if transposed:
        X = X.mT

    X = X / (torch.norm(X, dim=[-2, -1], keepdim=True) + 1e-7)

    coeffs = [
        (4.0848, -6.8946, 2.9270),
        (3.9505, -6.3029, 2.6377),
        (3.7418, -5.5913, 2.3037),
        (2.8769, -3.1427, 1.2046),
        (2.8366, -3.0525, 1.2012),
    ]
    fused_shape = X.shape
    if scaled_add_matmul is not None:
        X = X.reshape(-1, X.size(-2), X.size(-1)).contiguous()
    for a, b, c in coeffs[:steps]:
        A = X @ X.mT
        if scaled_add_matmul is not None:
            A = A.contiguous()
            B = scaled_add_matmul(
                A,
                A,
                A,
                alpha=c,
                beta=b,
            )
            X = scaled_add_matmul(
                B,
                X,
                X,
                alpha=1.0,
                beta=a,
            )
        else:
            B = b * A + c * A @ A
            X = a * X + B @ X

    if scaled_add_matmul is not None:
        X = X.reshape(fused_shape)
    if transposed:
        X = X.mT
    return X


def adamw_momentum_update(buf1, buf2, g, beta1, beta2, eps, use_bf16_optimizer_states):
    """AdamW momentum update with bfloat16 O2 optimizer support.

    Updates buf1 and buf2 in-place via lerp, and returns the corrected gradient.
    In O2 mode, computation is performed in float32 for numerical stability.

    Args:
        buf1: First moment estimate (exp_avg), updated in-place
        buf2: Second moment estimate (exp_avg_sq), updated in-place
        g: Current gradient
        beta1: Decay rate for first moment
        beta2: Decay rate for second moment
        eps: Numerical stability epsilon
        use_bf16_optimizer_states: Whether to use bfloat16 O2 optimizer mode
    Returns:
        g_corr: Corrected gradient = buf1 / (eps + sqrt(buf2))
    """
    if use_bf16_optimizer_states:
        buf1_fp32 = buf1.float()
        buf2_fp32 = buf2.float()
        g_fp32 = g.float()
        buf1_fp32.lerp_(g_fp32, 1 - beta1)
        buf2_fp32.lerp_(g_fp32.square(), 1 - beta2)
        g_corr = buf1_fp32 / (eps + buf2_fp32.sqrt())
        buf1.copy_(buf1_fp32)
        buf2.copy_(buf2_fp32)
    else:
        buf1.lerp_(g, 1 - beta1)
        buf2.lerp_(g.square(), 1 - beta2)
        g_corr = buf1 / (eps + buf2.sqrt())
    return g_corr


class MuonDistMeta:
    """Metadata container for managing distributed training states of the Muon optimizer"""
    shape: torch.Size = None  # dp shape
    tp_split_dim: int = -1
    ns_shape: torch.Size = None
    model_param: torch.nn.Parameter = None
    is_full_shape: bool = True
    param_ranges_in_bucket: tuple = None
    gbuf_local: Tuple[int, ...] = None

    def __init__(self, shape: torch.Size, tp_split_dim: int, ns_shape, gbuf_index, bucket_index, model_param,
                 is_full_shape, ns_input_range, param_ranges_in_bucket, gbuf_local):
        self.shape = shape
        self.tp_split_dim = tp_split_dim
        self.ns_shape = ns_shape
        self.gbuf_index = gbuf_index
        self.bucket_index = bucket_index
        self.model_param = model_param
        self.is_full_shape = is_full_shape
        self.ns_input_range = ns_input_range
        self.param_ranges_in_bucket = param_ranges_in_bucket
        self.gbuf_local = gbuf_local


def adjust_lr_wd_for_muon(lr: float, matched_adamw_rms: float, param_shape: torch.Size) -> float:
    """Scale learning rate for 2D Muon parameters based on tensor dimensions"""
    A, B = param_shape[-2:]
    adjusted_ratio = math.sqrt(max(A, B)) * matched_adamw_rms
    return lr * adjusted_ratio


def adjust_lr_wd_for_muon_conv(lr: float, matched_adamw_rms: float, param_shape: torch.Size) -> float:
    """Scale learning rate for 3D convolutional Muon parameters"""
    A, B, C = param_shape[:]
    adjusted_ratio = math.sqrt(max(A, B, C)) * matched_adamw_rms
    return lr * adjusted_ratio


class _CommContext:
    """Context for async communication operation"""

    def __init__(self, comm_type: str, bucket_boundary_infos: Dict,
                 boundary_params: List[Tuple[torch.nn.Parameter, torch.Tensor]],
                 ns_inputs: Dict[torch.nn.Parameter, torch.Tensor], async_op=True):
        self.comm_type = comm_type
        self.bucket_boundary_infos = bucket_boundary_infos
        self.boundary_params = boundary_params  # [(p, ns_input)] for is_full_shape=False
        self.ns_inputs: Dict[torch.nn.Parameter, torch.Tensor] = ns_inputs
        self.output_tensor: Optional[torch.Tensor] = None
        self.input_tensor: Optional[torch.Tensor] = None
        self.handle: Optional[torch.distributed.Work] = None
        self.async_op = async_op


class Muon(OptimizerStateMixin, torch.optim.Optimizer):

    # Give each regular Muon instance a stable local ID.
    _profile_instance_counter = 0
    """
    Muon - MomentUm Orthogonalized by Newton-schulz
    Muon internally runs standard SGD-momentum, and then performs an orthogonalization post-
    processing step, in which each 2D parameter's update is replaced with the nearest orthogonal
    matrix. To efficiently orthogonalize each update, we use a Newton-Schulz iteration.
    """

    def __init__(self, param_groups, lr=2e-2, weight_decay=0.1,
                 matched_adamw_rms=0.2, momentum=0.95, nesterov=True, ns_steps=5,
                 adamw_betas=(0.95, 0.95), adamw_eps=1e-8, mode='blockwise',
                 virtual_allocator=None, use_bf16_optimizer_states: bool = False,
                 use_fused_muon: bool = False):

        self.scaled_add_matmul = None
        if use_fused_muon:
            from PanGu.ops.ops_device import get_scaled_add_matmul
            self.scaled_add_matmul = get_scaled_add_matmul(dtype=torch.bfloat16)

        defaults = dict(lr=lr, weight_decay=weight_decay,
                        matched_adamw_rms=matched_adamw_rms,
                        momentum=momentum, nesterov=nesterov, ns_steps=ns_steps,
                        adamw_betas=adamw_betas, adamw_eps=adamw_eps)
        super().__init__(param_groups, defaults)
        self.distributed_mode = False
        self.mode = mode
        self.tp_group = None
        self.dist_metas = None
        self.gbuf_bucket_boundary_map = None
        self.virtual_allocator = virtual_allocator
        self.use_bf16_optimizer_states = use_bf16_optimizer_states
        self.use_fused_muon = use_fused_muon

        # HiF8/fused-momentum runtime.
        # Keep PanGu's existing use_fused_muon/scaled_add_matmul path for Newton-Schulz;
        # this runtime is used only for momentum-state production/compression.
        self._hif8_runtime = MuonRuntime(ns_reference=zeropower_via_newtonschulz5)
        momentum_cfg = self._hif8_runtime.config["momentum"]

        # Compatibility aliases.
        self.use_hif8_muon_state = self._hif8_runtime.compressed
        self.hif8_muon_group_size = momentum_cfg["group_size"] or 0
        self.hif8_muon_warmup_steps = momentum_cfg["warmup_steps"]
        self.hif8_muon_companding = self.use_hif8_muon_state and momentum_cfg["gamma"] != 1.0
        self.hif8_muon_companding_gamma = momentum_cfg["gamma"]

        if self._hif8_runtime.compressed and virtual_allocator is not None:
            raise ValueError("compressed HiF8 Muon momentum does not support virtual_allocator")
        if momentum_cfg["backend"] != "original" and use_bf16_optimizer_states:
            raise ValueError(
                "Drop-in fused/native momentum uses FP32 momentum arithmetic; "
                "disable use_bf16_optimizer_states."
            )

        if not dist.is_initialized() or dist.get_rank() == 0:
            print(
                "[Muon drop-in] "
                f"momentum_backend={momentum_cfg['backend']} "
                f"group_size={momentum_cfg['group_size']} "
                f"gamma={momentum_cfg['gamma']} "
                f"warmup_steps={momentum_cfg['warmup_steps']} "
                f"PanGu_NS_fused={int(self.use_fused_muon)}",
                flush=True,
            )

        # ============================================================
        # Optional Muon timing diagnostics.
        # Disabled by default; enable from launch.sh with:
        #   export MUON_TIMING_ENABLE=1
        #   export MUON_TIMING_START=401
        #   export MUON_TIMING_END=500
        # ============================================================
        self._muon_timing_enable = os.getenv("MUON_TIMING_ENABLE", "0").strip() == "1"
        self._muon_timing_start = int(os.getenv("MUON_TIMING_START", "401"))
        self._muon_timing_end = int(os.getenv("MUON_TIMING_END", "500"))
        self._muon_timing_active = False
        self._muon_timing_step = -1
        self._muon_timing_rows = []
        self._muon_timing_ns_events = []
        self._muon_timing_param_events = []
        self._muon_timing_comm_wait_ms = 0.0
        self._muon_timing_comm_types = set()
        # ============================================================
        # Per-shape prepare_momentum profiling
        #
        # Only sample a few steps because this creates one NPU Event
        # pair for every prepare_momentum() call.
        # ============================================================
        Muon._profile_instance_counter += 1
        self._muon_instance_id = Muon._profile_instance_counter

        self._muon_shape_profile_enable = (
            os.getenv("MUON_SHAPE_PROFILE_ENABLE", "0").strip() == "1"
        )
        self._muon_shape_profile_start = int(
            os.getenv("MUON_SHAPE_PROFILE_START", "291")
        )
        self._muon_shape_profile_end = int(
            os.getenv("MUON_SHAPE_PROFILE_END", "300")
        )

        # Current-step Event records:
        # (shape, numel, start_event, end_event)
        self._muon_shape_profile_events = []

        # Accumulated across sampled steps:
        # shape -> {
        #     calls,
        #     total_ms,
        #     total_numel_processed
        # }
        self._muon_shape_profile_stats = {}

        # Static shape distribution from ONE sampled step:
        # shape -> {
        #     params,
        #     numel_per_step
        # }
        self._muon_shape_profile_static = {}

        self._muon_shape_profile_static_done = False
        self._muon_shape_profile_sampled_steps = 0

        # Shape profiling is resolved inside the existing timing
        # synchronize, so require its window to be inside timing window.
        if self._muon_shape_profile_enable:
            if not self._muon_timing_enable:
                raise ValueError(
                    "MUON_SHAPE_PROFILE_ENABLE=1 requires "
                    "MUON_TIMING_ENABLE=1"
                )

            if (
                self._muon_shape_profile_start < self._muon_timing_start
                or self._muon_shape_profile_end > self._muon_timing_end
            ):
                raise ValueError(
                    "Muon shape-profile window must be inside "
                    "MUON_TIMING_START..MUON_TIMING_END"
                )

    def enable_distributed_mode(self, tp_group, dist_metas, gbuf_bucket_boundary_map):
        """Initialize Muon parallel info"""
        self.distributed_mode = True
        self.tp_group = tp_group
        self.dist_metas = dist_metas
        self.gbuf_bucket_boundary_map = gbuf_bucket_boundary_map

    def _update_muon_momentum(self) -> Dict[Tuple[int, int], Dict[torch.nn.Parameter, torch.Tensor]]:
        """Build Muon NS inputs locally.

        momentum.backend == "original":
            preserve the current PanGu path exactly.

        fused_fp32/native_hif8/fused_hif8:
            delegate momentum/Nesterov production to hif8_muon_dropin.
            Newton-Schulz remains owned by PanGu use_fused_muon/scaled_add_matmul.
        """
        # Reset per-step shape-profile Events.
        self._muon_shape_profile_events = []

        _shape_static_collecting = False
        
        if self.distributed_mode:
            gbuf_bucket_p_ns_map = {key: {} for key in self.gbuf_bucket_boundary_map.keys()}
        else:
            gbuf_bucket_p_ns_map = {"Full": {}}

        momentum_backend = self._hif8_runtime.config["momentum"]["backend"]

        for group in self.param_groups:
            if not group.get("use_muon", False):
                continue

            step = group.get("step", 0) + 1
            group["step"] = step
            momentum = group["momentum"]
            params = group["params"]

            for p in params:
                g = p.grad
                if g is None:
                    raise ValueError("Gradient cannot be None")
                if not (self.distributed_mode or g.dim() >= 2):
                    raise ValueError("In non-distributed mode, gradient must have dimension >= 2")

                state = self.state[p]

                if momentum_backend == "original":
                    # Keep your current baseline path unchanged.
                    if "muon_buffer_q" in state:
                        raise RuntimeError(
                            "Loaded compressed Muon momentum while momentum.backend=original; "
                            "restore with a matching drop-in config first."
                        )
                    if "muon_buffer" not in state:
                        if self.virtual_allocator is not None:
                            state["muon_buffer"] = self.virtual_allocator.create(g)
                        else:
                            state["muon_buffer"] = zeros_like_state(
                                g, self.use_bf16_optimizer_states
                            )

                    buf = state["muon_buffer"]
                    buf.mul_(momentum).add_(g)
                    g_for_ns = g.add(buf, alpha=momentum) if group["nesterov"] else buf
                    ns_input = g_for_ns.bfloat16()


                else:
                    # EasyASC fused producer is specialized for FP32
                    # gradient / momentum.
                    g_runtime = (
                        to_local_if_dtensor(g)
                        .float()
                        .contiguous()
                    )

                    # =================================================
                    # Per-shape prepare_momentum profiling
                    #
                    # IMPORTANT:
                    # Event starts AFTER float().contiguous().
                    #
                    # Therefore this measures prepare_momentum() itself,
                    # not gradient conversion / contiguous overhead.
                    # =================================================
                    _shape_profile_active = (
                        self._muon_shape_profile_enable
                        and self._muon_shape_profile_start
                        <= step
                        <= self._muon_shape_profile_end
                    )

                    _shape = tuple(g_runtime.shape)
                    _numel = int(g_runtime.numel())

                    # Collect shape distribution only once,
                    # on the first sampled step.
                    if (
                        _shape_profile_active
                        and not self._muon_shape_profile_static_done
                    ):
                        _shape_static_collecting = True

                        if _shape not in self._muon_shape_profile_static:
                            self._muon_shape_profile_static[_shape] = {
                                "params": 0,
                                "numel_per_step": 0,
                            }

                        _static = self._muon_shape_profile_static[_shape]
                        _static["params"] += 1
                        _static["numel_per_step"] += _numel

                    if _shape_profile_active:
                        _prep_start = torch.npu.Event(
                            enable_timing=True
                        )
                        _prep_end = torch.npu.Event(
                            enable_timing=True
                        )

                        _prep_start.record()

                        ns_input = self._hif8_runtime.prepare_momentum(
                            state,
                            g_runtime,
                            beta=momentum,
                            nesterov=group["nesterov"],
                            step=step,
                            allocator=None,
                        )

                        _prep_end.record()

                        self._muon_shape_profile_events.append(
                            (
                                _shape,
                                _numel,
                                _prep_start,
                                _prep_end,
                            )
                        )

                    else:
                        ns_input = self._hif8_runtime.prepare_momentum(
                            state,
                            g_runtime,
                            beta=momentum,
                            nesterov=group["nesterov"],
                            step=step,
                            allocator=None,
                        )

                    ns_input = to_local_if_dtensor(ns_input)

                key = "Full"
                if self.distributed_mode:
                    meta = self.dist_metas[p]
                    key = (meta.gbuf_index, meta.bucket_index)

                if key not in gbuf_bucket_p_ns_map:
                    gbuf_bucket_p_ns_map[key] = {}
                gbuf_bucket_p_ns_map[key][p] = ns_input

        if _shape_static_collecting:
            self._muon_shape_profile_static_done = True

        return gbuf_bucket_p_ns_map

    def _prepare_comm_context(self, buffer_key: Tuple[int, int],
                              ns_inputs: Dict[torch.nn.Parameter, torch.Tensor]) -> _CommContext:
        """Prepare communication context from ns_inputs."""
        bucket_boundary_infos = self.gbuf_bucket_boundary_map[buffer_key]

        # Separate full_shape and boundary parameters
        boundary_params = []
        for p, ns_input in ns_inputs.items():
            meta = self.dist_metas[p]
            if not meta.is_full_shape:
                boundary_params.append((p, ns_input))

        # Determine communication type
        comm_type = bucket_boundary_infos['comm_strategy']
        async_op = True

        return _CommContext(comm_type, bucket_boundary_infos, boundary_params, ns_inputs, async_op)

    def _launch_allgather_comm(self, ctx: _CommContext) -> None:
        """Launch async AllGather communication."""
        bucket_boundary_infos = ctx.bucket_boundary_infos
        dtype = torch.bfloat16
        device = torch.cuda.current_device()

        # Prepare tensor
        total_bucket_numel = bucket_boundary_infos['total_bucket_numel']
        gbuf_bucket_dp_group = bucket_boundary_infos['gbuf_bucket_dp_group']
        input_tensor = torch.empty(total_bucket_numel // gbuf_bucket_dp_group.size(), dtype=dtype, device=device)
        for p, ns_input in ctx.ns_inputs.items():
            meta = self.dist_metas[p]
            start, end = meta.gbuf_local
            input_tensor[start: end].copy_(ns_input.view(-1))

        output_tensor = torch.empty(total_bucket_numel, dtype=dtype, device=device)

        # Launch async all_gather
        ctx.handle = dist.all_gather_into_tensor(
            output_tensor=output_tensor,
            input_tensor=input_tensor,
            group=gbuf_bucket_dp_group,
            async_op=ctx.async_op
        )

        ctx.output_tensor = output_tensor

    def _launch_alltoall_comm(self, ctx: _CommContext) -> None:
        """Launch async AlltoAll communication."""

        bucket_boundary_infos = ctx.bucket_boundary_infos
        dtype = torch.bfloat16
        device = torch.cuda.current_device()

        # Prepare input/output tensor from boundary parameters
        cur_rank_in_dp = torch.distributed.get_rank(bucket_boundary_infos['gbuf_bucket_dp_group'])
        input_split_sizes = bucket_boundary_infos['input_split_sizes'][cur_rank_in_dp]
        output_split_sizes = bucket_boundary_infos['output_split_sizes'][cur_rank_in_dp]
        input_tensor = torch.empty(0, device=device, dtype=dtype)
        output_tensor = torch.empty(0, device=device, dtype=dtype)
        b_name_ranks_map = bucket_boundary_infos['b_name_ranks_map']
        if len(ctx.boundary_params) > 0:
            input_segments = []
            for p, ns_input in ctx.boundary_params:
                p_model_param = self.dist_metas[p].model_param
                p_comm_rank_list = b_name_ranks_map[p_model_param]
                for _ in range(len(p_comm_rank_list) - 1):
                    input_segments.append(ns_input)
            if input_segments:
                input_tensor = torch.cat(input_segments)
            total_out_numel = sum(output_split_sizes)
            output_tensor = torch.empty(total_out_numel, device=device, dtype=dtype)

        # Launch async all_to_all
        ctx.handle = dist.all_to_all_single(
            output=output_tensor,
            input=input_tensor,
            output_split_sizes=output_split_sizes,
            input_split_sizes=input_split_sizes,
            group=bucket_boundary_infos['gbuf_bucket_dp_group'],
            async_op=ctx.async_op
        )

        ctx.output_tensor = output_tensor

    def _complete_allgather_comm(self, ctx: _CommContext) -> Dict[torch.nn.Parameter, torch.Tensor]:
        """Complete AllGather and return full ns_inputs."""

        full_ns_inputs = ctx.ns_inputs.copy()
        for p, _ in ctx.boundary_params:
            meta = self.dist_metas[p]
            start, end = meta.param_ranges_in_bucket
            full_ns_inputs[p] = ctx.output_tensor[start: end]

        for p, ns_inputs in full_ns_inputs.items():
            shape = self.dist_metas[p].shape
            full_ns_inputs[p] = ns_inputs.view(shape)

        return full_ns_inputs

    def _complete_alltoall_comm(self, ctx: _CommContext) -> Dict[torch.nn.Parameter, torch.Tensor]:
        """Complete AlltoAll and return full ns_inputs."""

        bucket_boundary_infos = ctx.bucket_boundary_infos
        cur_rank_in_dp = torch.distributed.get_rank(bucket_boundary_infos['gbuf_bucket_dp_group'])
        output_split_sizes = bucket_boundary_infos['output_split_sizes'][cur_rank_in_dp]

        # Build complete ns_inputs, Process received data
        full_ns_inputs = ctx.ns_inputs.copy()
        start = 0
        b_name_ranks_map = bucket_boundary_infos['b_name_ranks_map']
        for p, ns_input in ctx.boundary_params:
            p_model_param = self.dist_metas[p].model_param
            p_comm_rank_list = b_name_ranks_map[p_model_param]
            p_full_segments = []
            for r in p_comm_rank_list:
                if r == cur_rank_in_dp:
                    p_full_segments.append(ns_input)
                else:
                    receive_numel = output_split_sizes[r]
                    p_full_segments.append(ctx.output_tensor[start: start + receive_numel])
                    start += receive_numel
            full_ns_inputs[p] = torch.cat(p_full_segments)

        for p, ns_inputs in full_ns_inputs.items():
            shape = self.dist_metas[p].shape
            full_ns_inputs[p] = ns_inputs.view(shape)

        return full_ns_inputs

    def _muon_timing_event_start(self):
        if not self._muon_timing_active:
            return None
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        return start, end

    def _muon_timing_event_stop(self, pair, bucket=None):
        if pair is None:
            return
        pair[1].record()
        if bucket is not None:
            bucket.append(pair)

    def _muon_timing_finish_step(self, momentum_pair, adamw_pair, wall_start):
        if not self._muon_timing_active:
            return

        # Diagnostic-only synchronization so Event results are readable.
        torch.npu.synchronize()
        # ============================================================
        # Resolve per-shape prepare_momentum Events
        # ============================================================
        _shape_profile_active = (
            self._muon_shape_profile_enable
            and self._muon_shape_profile_start
            <= self._muon_timing_step
            <= self._muon_shape_profile_end
        )

        if _shape_profile_active:
            self._muon_shape_profile_sampled_steps += 1

            for (
                _shape,
                _numel,
                _start_event,
                _end_event,
            ) in self._muon_shape_profile_events:

                _ms = float(
                    _start_event.elapsed_time(_end_event)
                )

                if _shape not in self._muon_shape_profile_stats:
                    self._muon_shape_profile_stats[_shape] = {
                        "calls": 0,
                        "total_ms": 0.0,
                        "total_numel_processed": 0,
                    }

                _stat = self._muon_shape_profile_stats[_shape]

                _stat["calls"] += 1
                _stat["total_ms"] += _ms
                _stat["total_numel_processed"] += _numel

            # Events are no longer needed after synchronization.
            self._muon_shape_profile_events = []

        momentum_ms = (
            float(momentum_pair[0].elapsed_time(momentum_pair[1]))
            if momentum_pair is not None else 0.0
        )
        ns_ms = sum(
            float(start.elapsed_time(end))
            for start, end in self._muon_timing_ns_events
        )
        param_update_ms = sum(
            float(start.elapsed_time(end))
            for start, end in self._muon_timing_param_events
        )
        adamw_ms = (
            float(adamw_pair[0].elapsed_time(adamw_pair[1]))
            if adamw_pair is not None else 0.0
        )
        muon_step_wall_ms = (
            (time.perf_counter() - wall_start) * 1000.0
            if wall_start is not None else 0.0
        )

        row = {
            "step": self._muon_timing_step,
            "momentum_ms": momentum_ms,
            "ns_ms": ns_ms,
            "param_update_ms": param_update_ms,
            "comm_wait_ms": self._muon_timing_comm_wait_ms,
            "adamw_ms": adamw_ms,
            "muon_step_wall_ms": muon_step_wall_ms,
            "comm_types": tuple(sorted(self._muon_timing_comm_types)),
        }
        self._muon_timing_rows.append(row)

        if self._muon_timing_step == self._muon_timing_end:
            rows = self._muon_timing_rows

            def avg(key):
                return sum(r[key] for r in rows) / len(rows)

            comm_types = sorted({
                comm_type
                for r in rows
                for comm_type in r["comm_types"]
            })

            if (
                not dist.is_available()
                or not dist.is_initialized()
                or dist.get_rank() == 0
            ):
                print(
                    f"[MUON TIMING AVG {self._muon_timing_start}-{self._muon_timing_end}] "
                    f"n={len(rows)} | "
                    f"momentum={avg('momentum_ms'):.3f} ms | "
                    f"NS={avg('ns_ms'):.3f} ms | "
                    f"param_update={avg('param_update_ms'):.3f} ms | "
                    f"comm_exposed_wait={avg('comm_wait_ms'):.3f} ms | "
                    f"AdamW={avg('adamw_ms'):.3f} ms | "
                    f"Muon_step_wall={avg('muon_step_wall_ms'):.3f} ms | "
                    f"comm_types={comm_types}",
                    flush=True,
                )

        # ============================================================
        # Print final per-shape prepare_momentum report
        # ============================================================
        if (
            self._muon_shape_profile_enable
            and self._muon_timing_step
            == self._muon_shape_profile_end
        ):
            _backend = self._hif8_runtime.config[
                "momentum"
            ]["backend"]

            _static = self._muon_shape_profile_static
            _stats = self._muon_shape_profile_stats

            _num_params = sum(
                x["params"]
                for x in _static.values()
            )

            _total_numel = sum(
                x["numel_per_step"]
                for x in _static.values()
            )

            _total_calls = sum(
                x["calls"]
                for x in _stats.values()
            )

            _total_prepare_ms = sum(
                x["total_ms"]
                for x in _stats.values()
            )

            _sampled_steps = (
                self._muon_shape_profile_sampled_steps
            )

            if (
                not dist.is_available()
                or not dist.is_initialized()
                or dist.get_rank() == 0
            ):
                print(
                    "\n"
                    "====================================================\n"
                    f"[MUON SHAPE PROFILE] "
                    f"Muon#{self._muon_instance_id} "
                    f"backend={_backend}\n"
                    f"steps="
                    f"{self._muon_shape_profile_start}-"
                    f"{self._muon_shape_profile_end} "
                    f"sampled_steps={_sampled_steps}\n"
                    f"num_muon_params={_num_params}\n"
                    f"total_numel_per_step={_total_numel}\n"
                    f"prepare_momentum_calls={_total_calls}\n"
                    f"prepare_calls_per_step="
                    f"{_total_calls / max(_sampled_steps, 1):.1f}\n"
                    f"prepare_total_ms={_total_prepare_ms:.3f}\n"
                    f"prepare_avg_ms_per_step="
                    f"{_total_prepare_ms / max(_sampled_steps, 1):.3f}\n"
                    "----------------------------------------------------",
                    flush=True,
                )

                # Slowest shapes first.
                _ordered_shapes = sorted(
                    _stats.items(),
                    key=lambda kv: kv[1]["total_ms"],
                    reverse=True,
                )

                for _shape, _stat in _ordered_shapes:
                    _static_stat = _static.get(
                        _shape,
                        {
                            "params": 0,
                            "numel_per_step": 0,
                        },
                    )

                    _calls = _stat["calls"]
                    _total_ms = _stat["total_ms"]

                    print(
                        f"[SHAPE] "
                        f"shape={_shape} | "
                        f"params_per_step="
                        f"{_static_stat['params']} | "
                        f"numel_per_step="
                        f"{_static_stat['numel_per_step']} | "
                        f"calls={_calls} | "
                        f"total_ms={_total_ms:.3f} | "
                        f"avg_ms_per_step="
                        f"{_total_ms / max(_sampled_steps, 1):.3f} | "
                        f"avg_ms_per_call="
                        f"{_total_ms / max(_calls, 1):.6f}",
                        flush=True,
                    )

                print(
                    "====================================================\n",
                    flush=True,
                )

        self._muon_timing_active = False

    def _apply_newtonschulz_update_per_buffer(self, buffer_key: Tuple[int, int],
                                              full_ns_inputs: Dict[torch.nn.Parameter, torch.Tensor]) -> None:
        """Apply Newton-Schulz update with full shape ns_inputs."""
        for group in self.param_groups:
            if not group.get("use_muon", False):
                continue

            lr = group["lr"]
            weight_decay = group["weight_decay"]
            ns_steps = group["ns_steps"]
            matched_adamw_rms = group["matched_adamw_rms"]

            for p in group["params"]:
                if p not in full_ns_inputs:
                    continue

                ns_input = full_ns_inputs[p]
                tp_split_dim = -1
                ns_shape = None

                if self.distributed_mode:
                    meta = self.dist_metas[p]
                    buf_idx, bucket_idx = buffer_key
                    if meta.gbuf_index != buf_idx or meta.bucket_index != bucket_idx:
                        continue
                    if self.mode != 'blockwise':
                        tp_split_dim = meta.tp_split_dim
                        ns_shape = meta.ns_shape

                # ============================================================
                # DEBUG: inspect the two very large Muon tensors
                # ============================================================
                _debug_target = ns_input.numel() in (
                    125829120,
                    62914560,
                )
                
                if _debug_target:
                    _rank = dist.get_rank() if dist.is_initialized() else 0
                
                    if _rank == 0:
                        print(
                            f"[MUON SHAPE BEFORE NS] "
                            f"local_ns_input_shape={tuple(ns_input.shape)} | "
                            f"local_numel={ns_input.numel()} | "
                            f"model_shape={tuple(meta.shape)} | "
                            f"ns_shape={tuple(ns_shape) if ns_shape is not None else None} | "
                            f"tp_split_dim={tp_split_dim}",
                            flush=True,
                        )
        
                # TP gather if needed
                if tp_split_dim != -1:
                    tp_world_size = dist.get_world_size(self.tp_group)
                    tp_rank = dist.get_rank(self.tp_group)
                    shards = [torch.empty_like(ns_input) for _ in range(tp_world_size)]

                    _comm_t0 = time.perf_counter() if self._muon_timing_active else None
                    dist.all_gather(shards, ns_input, self.tp_group)
                    if _comm_t0 is not None:
                        self._muon_timing_comm_wait_ms += (
                            time.perf_counter() - _comm_t0
                        ) * 1000.0
                    if self._muon_timing_active:
                        self._muon_timing_comm_types.add("tp_all_gather")

                    ns_input = torch.cat(shards, dim=tp_split_dim)

                # Reshape if needed
                if ns_shape is not None:
                    origin_shape = ns_input.shape
                    ns_input = ns_input.view(ns_shape)

                if _debug_target:
                    _rank = dist.get_rank() if dist.is_initialized() else 0
                
                    if _rank == 0:
                        print(
                            f"[MUON SHAPE ACTUAL NS INPUT] "
                            f"shape={tuple(ns_input.shape)} | "
                            f"numel={ns_input.numel()}",
                            flush=True,
                        )

                # Newton-Schulz update timing
                _ns_pair = self._muon_timing_event_start()

                if len(ns_input.shape) == 3 and ns_input.shape[1] == 1:
                    update = zeropower_via_newtonschulz5(
                        ns_input.squeeze(1),
                        steps=ns_steps,
                        scaled_add_matmul=self.scaled_add_matmul,
                    ).unsqueeze(1)
                    adjusted_lr = adjust_lr_wd_for_muon_conv(
                        lr, matched_adamw_rms, ns_input.shape
                    )
                else:
                    update = zeropower_via_newtonschulz5(
                        ns_input,
                        steps=ns_steps,
                        scaled_add_matmul=self.scaled_add_matmul,
                    )
                    adjusted_lr = adjust_lr_wd_for_muon(
                        lr, matched_adamw_rms, ns_input.shape
                    )

                self._muon_timing_event_stop(
                    _ns_pair, self._muon_timing_ns_events
                )

                if ns_shape is not None:
                    update = update.view(origin_shape)

                # Slice TP part
                if tp_split_dim != -1:
                    update = update.chunk(tp_world_size, dim=tp_split_dim)[tp_rank]

                # Slice DP part
                if self.distributed_mode:
                    dist_meta = self.dist_metas[p]
                    local_start, local_end = dist_meta.ns_input_range
                    update = update.reshape(-1)[local_start: local_end]

                # Weight decay and actual parameter update timing
                _param_pair = self._muon_timing_event_start()
                p.data.mul_(1 - lr * weight_decay)
                p.data.add_(update, alpha=-adjusted_lr)
                self._muon_timing_event_stop(
                    _param_pair, self._muon_timing_param_events
                )

    def _update_adamw_params(self) -> None:
        """Update non-Muon parameters with AdamW."""
        for group in self.param_groups:
            if group.get("use_muon", False):
                continue

            step = group.get('step', 0) + 1
            group['step'] = step
            lr = group['lr']
            weight_decay = group['weight_decay']
            beta1, beta2 = group['adamw_betas']
            eps = group['adamw_eps']

            for p in group["params"]:
                g = p.grad
                state = self.state[p]
                if len(state) == 0:
                    if self.virtual_allocator is not None:
                        state['adamw_exp_avg'], state['adamw_exp_avg_sq'] = \
                            self.virtual_allocator.init_exp(p)
                    else:
                        state['adamw_exp_avg'] = zeros_like_state(g, self.use_bf16_optimizer_states)
                        state['adamw_exp_avg_sq'] = zeros_like_state(g, self.use_bf16_optimizer_states)

                buf1 = state['adamw_exp_avg']
                buf2 = state['adamw_exp_avg_sq']

                g_corr = adamw_momentum_update(
                    buf1, buf2, g, beta1, beta2, eps, self.use_bf16_optimizer_states)

                bias_correction1 = 1 - beta1 ** step
                bias_correction2 = 1 - beta2 ** step
                scale = bias_correction1 / bias_correction2 ** 0.5

                p.data.mul_(1 - lr * weight_decay)
                p.data.add_(g_corr, alpha=-lr / scale)

    def step(self) -> None:
        """Perform one optimization step with async communication pipeline."""

        muon_groups = [
            group for group in self.param_groups
            if group.get("use_muon", False)
        ]
        if muon_groups:
            timing_step = int(muon_groups[0].get("step", 0)) + 1
        else:
            timing_step = -1

        self._muon_timing_step = timing_step
        self._muon_timing_active = (
            self._muon_timing_enable
            and self._muon_timing_start <= timing_step <= self._muon_timing_end
        )

        self._muon_timing_ns_events = []
        self._muon_timing_param_events = []
        self._muon_timing_comm_wait_ms = 0.0
        self._muon_timing_comm_types = set()

        wall_start = time.perf_counter() if self._muon_timing_active else None

        # Step 1: Build Muon NS inputs locally. This is the momentum section.
        momentum_pair = self._muon_timing_event_start()
        gbuf_bucket_p_ns_map = self._update_muon_momentum()
        self._muon_timing_event_stop(momentum_pair)

        if not self.distributed_mode:
            self._apply_newtonschulz_update_per_buffer(
                None, gbuf_bucket_p_ns_map["Full"]
            )

            adamw_pair = self._muon_timing_event_start()
            self._update_adamw_params()
            self._muon_timing_event_stop(adamw_pair)

            self._muon_timing_finish_step(
                momentum_pair, adamw_pair, wall_start
            )
            return

        # Step 2: Pipeline async communication and NS updates.
        bucket_keys = list(gbuf_bucket_p_ns_map.keys())
        num_buckets = len(bucket_keys)

        if num_buckets == 0:
            adamw_pair = self._muon_timing_event_start()
            self._update_adamw_params()
            self._muon_timing_event_stop(adamw_pair)
            self._muon_timing_finish_step(
                momentum_pair, adamw_pair, wall_start
            )
            return

        prev_ctx = None

        for i, buffer_key in enumerate(bucket_keys):
            ctx = self._prepare_comm_context(
                buffer_key, gbuf_bucket_p_ns_map[buffer_key]
            )

            if self._muon_timing_active:
                self._muon_timing_comm_types.add(ctx.comm_type)

            if ctx.comm_type == "all_gather":
                self._launch_allgather_comm(ctx)
            elif ctx.comm_type == "all_to_all":
                self._launch_alltoall_comm(ctx)
            else:
                raise ValueError(f"Unknown Muon comm type: {ctx.comm_type}")

            # Wait only when the previous bucket is actually needed.
            # The measured value is exposed communication wait, i.e. the
            # communication latency not hidden by overlap with computation.
            if prev_ctx is not None:
                if prev_ctx.handle is not None:
                    _comm_t0 = (
                        time.perf_counter() if self._muon_timing_active else None
                    )
                    prev_ctx.handle.wait()
                    if _comm_t0 is not None:
                        self._muon_timing_comm_wait_ms += (
                            time.perf_counter() - _comm_t0
                        ) * 1000.0
                    prev_ctx.handle = None

                if prev_ctx.comm_type == "all_gather":
                    full_ns_inputs = self._complete_allgather_comm(prev_ctx)
                elif prev_ctx.comm_type == "all_to_all":
                    full_ns_inputs = self._complete_alltoall_comm(prev_ctx)
                else:
                    raise ValueError("Error comm type in Muon.")

                prev_buffer_key = bucket_keys[i - 1]
                self._apply_newtonschulz_update_per_buffer(
                    prev_buffer_key, full_ns_inputs
                )

            prev_ctx = ctx
      # Handle final communication.
        if prev_ctx is not None:
            if prev_ctx.handle is not None:
                _comm_t0 = (
                    time.perf_counter() if self._muon_timing_active else None
                )
                prev_ctx.handle.wait()
                if _comm_t0 is not None:
                    self._muon_timing_comm_wait_ms += (
                        time.perf_counter() - _comm_t0
                    ) * 1000.0
                prev_ctx.handle = None

            if prev_ctx.comm_type == "all_gather":
                full_ns_inputs = self._complete_allgather_comm(prev_ctx)
            elif prev_ctx.comm_type == "all_to_all":
                full_ns_inputs = self._complete_alltoall_comm(prev_ctx)
            else:
                raise ValueError("Error comm type in Muon.")

            last_buffer_key = bucket_keys[-1]
            self._apply_newtonschulz_update_per_buffer(
                last_buffer_key, full_ns_inputs
            )

        # Step 3: AdamW branch inside the mixed optimizer.
        adamw_pair = self._muon_timing_event_start()
        self._update_adamw_params()
        self._muon_timing_event_stop(adamw_pair)

        if self.virtual_allocator is not None:
            self.print_swap_flag = not hasattr(self, "print_swap_flag")
            self.virtual_allocator.print_swap_size(self.print_swap_flag)

        self._muon_timing_finish_step(
            momentum_pair, adamw_pair, wall_start
        )


class FsdpMuon(torch.optim.Optimizer):
    """
    Muon - MomentUm Orthogonalized by Newton-schulz
    Optimized: Batched LR synchronization to remove broadcast latency loop.
    """

    def __init__(self, param_groups, data_parallel_group, tp_group, lr=2e-2, weight_decay=0.1,
                 matched_adamw_rms=0.2, momentum=0.95, nesterov=True, ns_steps=5,
                 adamw_betas=(0.95, 0.95), adamw_eps=1e-8, mode='blockwise',
                 use_bf16_optimizer_states: bool = False,
                 use_fused_muon: bool = False):

        if os.environ.get("HIF8_MUON_STATE", "0").strip() == "1":
            raise NotImplementedError(
                "HIF8_MUON_STATE=1 is implemented for Muon/DistributedOptimizer, "
                "not FsdpMuon. FSDP replication, state synchronization and checkpoint "
                "paths need separate adaptation."
            )
        self.scaled_add_matmul = None
        if use_fused_muon:
            from PanGu.ops.ops_device import get_scaled_add_matmul
            self.scaled_add_matmul = get_scaled_add_matmul(dtype=torch.bfloat16)

        defaults = dict(lr=lr, weight_decay=weight_decay,
                        matched_adamw_rms=matched_adamw_rms,
                        momentum=momentum, nesterov=nesterov, ns_steps=ns_steps,
                        adamw_betas=adamw_betas, adamw_eps=adamw_eps)
        super().__init__(param_groups, defaults)
        self.mode = mode
        self.dp_group = data_parallel_group
        self.tp_group = tp_group
        self.dp_size = self.dp_group.size()
        self.first_step_done = False
        self.use_bf16_optimizer_states = use_bf16_optimizer_states
        self.use_fused_muon = use_fused_muon

        self.group_inputs_batches_cache = {}
        self.un_shard_group_inputs_batches_cache = {}
        self.replicate_param_assignment = {}
        self.replicate_broadcast_buffers = {}
        try:
            args = get_args()
            self.comm_strategy = args.muon_fsdp_comm_strategy
            self.muon_replicate_split = getattr(args, "muon_replicate_count", None) or 0
        except ImportError:
            self.comm_strategy = 'all_gather'
            self.muon_replicate_split = 0
        if self.comm_strategy == "mixed":
            self._init_mixed_groups()

        # Initialize replicate group for HSDP optimization
        self._init_replicate_group()

        log_single_rank(logging.INFO,
            f"The communication strategy of the FsdpMuon optimizer is {self.comm_strategy}", rank=0)

    def _init_mixed_groups(self):
        import PanGu.distributed.parallel_state as pangu_ps

        intra_dp_cp_group = pangu_ps.get_group("hsdp_intra_dp_cp")
        intra_expt_dp_group = pangu_ps.get_group("hsdp_intra_expert_dp")
        if self.dp_group == intra_dp_cp_group:
            self.muon_outer_dp_group = pangu_ps.get_group("muon_inter_dp_cp")
            self.muon_inner_dp_group = pangu_ps.get_group("muon_intra_dp_cp")
        elif self.dp_group == intra_expt_dp_group:
            self.muon_outer_dp_group = pangu_ps.get_group("muon_inter_expert_dp")
            self.muon_inner_dp_group = pangu_ps.get_group("muon_intra_expert_dp")

        self.muon_outer_dp_size = self.muon_outer_dp_group.size()
        self.muon_inner_dp_size = self.muon_inner_dp_group.size()

    def _init_replicate_group(self):
        """Initialize replicate group for HSDP optimization.

        In HSDP scenario, when dp_group is the PGC hsdp_intra_dp_cp group,
        the inter group represents the replicate domain where weights are duplicated.
        """
        import PanGu.distributed.parallel_state as pangu_ps

        self.replicate_group = None
        self.replicate_size = 1
        self.replicate_rank = 0

        self.recovery_group = None
        self.is_expert_instance = any(
            g.get("is_expert_parallel", False) for g in self.param_groups)
        is_expert_instance = self.is_expert_instance

        # Check DP scenario
        intra_dp_cp_group = pangu_ps.get_group("hsdp_intra_dp_cp")
        if not is_expert_instance and self.dp_group == intra_dp_cp_group:
            inter_group = pangu_ps.get_group("hsdp_inter_dp_cp", check_initialized=False)
            if inter_group is not None and self.muon_replicate_split > 1:
                a_group = pangu_ps.get_group("muon_replicate_group", check_initialized=False)
                if a_group is not None:
                    inter_group = a_group
            if inter_group is not None:
                self.replicate_group = inter_group
                self.replicate_size = inter_group.size()
                self.replicate_rank = torch.distributed.get_rank(inter_group)
                log_single_rank(
                    logging.INFO,
                    f"FsdpMuon: Using inter partial DP group for replicate distribution. "
                    f"replicate_size={self.replicate_size}, replicate_rank={self.replicate_rank}",
                    rank=0)

        intra_expt_dp_group = pangu_ps.get_group("hsdp_intra_expert_dp")
        if is_expert_instance and self.dp_group == intra_expt_dp_group:
            inter_expt_group = pangu_ps.get_group("hsdp_inter_expert_dp", check_initialized=False)
            if inter_expt_group is not None and self.muon_replicate_split > 1:
                a_expt_group = pangu_ps.get_group("muon_replicate_expert_group", check_initialized=False)
                if a_expt_group is not None:
                    inter_expt_group = a_expt_group
            if inter_expt_group is not None:
                self.replicate_group = inter_expt_group
                self.replicate_size = inter_expt_group.size()
                self.replicate_rank = torch.distributed.get_rank(inter_expt_group)
                log_single_rank(
                    logging.INFO,
                    f"FsdpMuon: Using inter partial expert DP group for replicate distribution. "
                    f"replicate_size={self.replicate_size}, replicate_rank={self.replicate_rank}",
                    rank=0)
        if self.muon_replicate_split > 1:
            recovery_group_name = (
                "muon_recovery_expert_group" if is_expert_instance else "muon_recovery_group"
            )
            self.recovery_group = pangu_ps.get_group(recovery_group_name, check_initialized=False)
            b_ranks = pangu_ps.get_group_ranks(recovery_group_name, check_initialized=False)
            log_single_rank(
                logging.INFO,
                f"FsdpMuon[{ 'expert' if is_expert_instance else 'dense' }] step-recovery topology: "
                f"global_rank={torch.distributed.get_rank()} "
                f"A_group_size={self.replicate_size} A_group_rank={self.replicate_rank} "
                f"B_group_ranks={b_ranks} replica_cnt={len(b_ranks) if b_ranks else 0}",
                rank=0)

    def _iter_recovery_state_items(self):
        for g_idx, group in enumerate(self.param_groups):
            state_keys = (
                ("muon_buffer",)
                if group.get("use_muon", False)
                else ("adamw_exp_avg", "adamw_exp_avg_sq")
            )

            for p_idx, param in enumerate(group["params"]):
                state = self.state.get(param)
                if not state:
                    continue

                for state_key in state_keys:
                    if state_key not in state:
                        raise RuntimeError(
                            f"FsdpMuon recovery state {state_key} is unavailable"
                        )
                    yield g_idx, p_idx, state_key, to_local_if_dtensor(state[state_key])

    def iter_recovery_state_tensors(self):
        for _, _, _, tensor in self._iter_recovery_state_items():
            yield tensor

    def recovery_state_meta(self):
        metas = []
        total_bytes = 0
        for g_idx, p_idx, state_key, t in self._iter_recovery_state_items():
            metas.append(
                (g_idx, p_idx, state_key, tuple(t.shape), str(t.dtype), t.numel())
            )
            total_bytes += t.numel() * t.element_size()
        return len(metas), total_bytes, metas

    def _verify_recovery_state_consistency(self):
        if self.recovery_group is None:
            return

        count, total_bytes, metas = self.recovery_state_meta()
        digest = str(metas)
        local_summary = (count, total_bytes, digest)

        gathered = [None] * torch.distributed.get_world_size(self.recovery_group)
        torch.distributed.all_gather_object(gathered, local_summary, group=self.recovery_group)
        first = gathered[0]
        for other in gathered[1:]:
            if other != first:
                rank = torch.distributed.get_rank()
                raise RuntimeError(
                    f"FsdpMuon B-group recovery state metadata mismatch on rank {rank}: "
                    f"local={local_summary[:2]} vs peer={other[:2]}. "
                    f"This means B-group endpoints hold different state layouts; "
                    f"step recovery would produce send/recv length mismatch. "
                    f"First digest: {first[2][:200]}... Other digest: {other[2][:200]}..."
                )

        log_single_rank(
            logging.INFO,
            f"FsdpMuon B-group recovery state consistency check passed: "
            f"count={count} total_bytes={total_bytes} "
            f"B_group_size={torch.distributed.get_world_size(self.recovery_group)}",
            rank=0)

    def _assign_params_by_size(self, params: List[torch.nn.Parameter]) -> Dict[torch.nn.Parameter, int]:
        """Assign params to replicate ranks by size for load balancing.

        Uses greedy algorithm: assign each param to the rank with smallest total size.
        This ensures approximately optimal load balancing.

        Args:
            params: List of parameters to assign

        Returns:
            Dict mapping param -> assigned rank
        """
        if self.replicate_size <= 1:
            return {}

        # Filter params with grad
        params_with_grad = [p for p in params if p.grad is not None]
        if not params_with_grad:
            return {}

        # Sort by numel descending for better load balancing
        sorted_params = sorted(params_with_grad, key=lambda p: p.numel(), reverse=True)

        # Greedy assignment: assign each param to the rank with smallest total size
        rank_sizes = [0] * self.replicate_size
        assignment = {}

        for p in sorted_params:
            # Find rank with minimum total size
            min_rank = min(range(self.replicate_size), key=lambda r: rank_sizes[r])
            assignment[p] = min_rank
            rank_sizes[min_rank] += p.numel()

        return assignment

    def is_dim0_sharded_by_dp(self, dt, dp_group):
        """Sharded by fsdp"""
        if not hasattr(dt, 'device_mesh'):
            return False
        mesh = dt.device_mesh
        for mesh_dim, placement in enumerate(dt.placements):
            if mesh.get_group(mesh_dim) is dp_group:
                if isinstance(placement, Shard) and placement.dim == 0:
                    return True
        return False

    def _update_muon_momentum(self) -> Dict[int, Dict[torch.nn.Parameter, torch.Tensor]]:
        un_shard_group_p_ns_map = defaultdict(dict)
        fsdp_group_p_ns_map = defaultdict(dict)
        for group_key, group in enumerate(self.param_groups):
            if not group.get("use_muon", False):
                continue
            step = group.get('step', 0) + 1
            group['step'] = step
            momentum = group['momentum']
            params = group["params"]

            # Distribute params across replicate group for HSDP optimization
            if self.replicate_size > 1:
                # Filter to only process params assigned to current rank
                assignment = self.replicate_param_assignment[group_key]
                params = [p for p in params if assignment.get(p, -1) == self.replicate_rank]

            for p in params:
                g = p.grad
                if g is None:
                    continue
                state = self.state[p]
                if "muon_buffer" not in state:
                    state["muon_buffer"] = zeros_like_state(g, self.use_bf16_optimizer_states)
                buf = state["muon_buffer"]
                buf.mul_(momentum).add_(g)
                g = g.add(buf, alpha=momentum) if group['nesterov'] else buf
                # NS input is always BF16 for performance; in O2 mode g is already BF16
                ns_input = g.bfloat16()
                ns_input = to_local_if_dtensor(ns_input)
                is_sharded = self.is_dim0_sharded_by_dp(p, self.dp_group)
                not_allgather = getattr(p, 'not_allgather', False)
                if not is_sharded or not_allgather:
                    un_shard_group_p_ns_map[group_key][p] = ns_input
                else:
                    fsdp_group_p_ns_map[group_key][p] = ns_input

        return un_shard_group_p_ns_map, fsdp_group_p_ns_map

    def _sync_lrs_batched(self, group_params, p_update_map, p_rank_map, comm_group):
        """
        Synchronize Adjusted LRs using a batched AllReduce (SUM).
        """
        device = torch.cuda.current_device()
        target_params = [p for p in group_params if p in p_rank_map]

        if not target_params:
            return None, None

        my_rank = dist.get_rank(comm_group)
        lr_vector = torch.zeros(len(target_params), dtype=torch.float32, device=device)

        for i, p in enumerate(target_params):
            owner_rank = p_rank_map[p]
            if owner_rank == my_rank and p in p_update_map:
                lr_vector[i] = p_update_map[p]["adjusted_lr"]

        dist.all_reduce(lr_vector, op=dist.ReduceOp.SUM, group=comm_group)

        return target_params, lr_vector

    def _apply_updates_from_shard_maps(self, group, local_param_update_map, lr_map):
        lr = group["lr"]
        weight_decay = group["weight_decay"]
        decay_factor = 1.0 - lr * weight_decay

        target_params, lr_vector = lr_map
        if lr_vector is None:
            return

        for i, p in enumerate(target_params):
            if p in local_param_update_map:
                update = local_param_update_map[p]
                local_param = to_local_if_dtensor(p.data)
                update = update.view(local_param.shape)
                adjusted_lr_tensor = lr_vector[i]
                local_param.mul_(decay_factor)
                local_param.addcmul_(update, adjusted_lr_tensor, value=-1.0)

    def _broadcast_params_fused(self, is_muon: bool) -> None:
        """Fused broadcast for params with 512-byte alignment.

        Groups params by (src_rank, dtype), packs into contiguous buffer with padding,
        then broadcasts in a single operation per group.

        Args:
            is_muon: True for muon params, False for adamw params
        """
        if self.replicate_size <= 1:
            return

        device = torch.cuda.current_device()
        ALIGNMENT = 512  # bytes

        for group_key, group in enumerate(self.param_groups):
            if group.get("use_muon", False) != is_muon:
                continue

            assignment = self.replicate_param_assignment.get(group_key, {})
            if not assignment:
                continue

            # Group params by (src_rank, dtype)
            rank_dtype_params = defaultdict(list)
            for p, src_rank in assignment.items():
                local_param = to_local_if_dtensor(p.data)
                dtype = local_param.dtype
                rank_dtype_params[(src_rank, dtype)].append(p)

            # Process each (src_rank, dtype) combination
            for (src_rank, dtype), params in rank_dtype_params.items():
                if not params:
                    continue

                element_size = torch.tensor([], dtype=dtype, device=device).element_size()
                alignment_elements = ALIGNMENT // element_size

                # Calculate total size with padding for each param
                param_offsets = []  # [(p, offset_in_buffer, actual_numel, padded_numel), ...]
                total_size = 0

                for p in params:
                    local_param = to_local_if_dtensor(p.data)
                    actual_numel = local_param.numel()
                    # Pad to 512-byte alignment
                    padded_numel = ((actual_numel + alignment_elements - 1) // alignment_elements) * alignment_elements
                    param_offsets.append((p, total_size, actual_numel, padded_numel))
                    total_size += padded_numel

                if total_size == 0:
                    continue

                # Create or reuse buffer
                cache_key = (group_key, src_rank, dtype, is_muon)
                if cache_key not in self.replicate_broadcast_buffers:
                    self.replicate_broadcast_buffers[cache_key] = torch.empty(total_size, dtype=dtype, device=device)

                buffer = self.replicate_broadcast_buffers[cache_key]

                # Pack: copy params to buffer (with padding)
                if self.replicate_rank == src_rank:
                    for p, offset, actual_numel, padded_numel in param_offsets:
                        local_param = to_local_if_dtensor(p.data)
                        buffer[offset:offset + actual_numel].copy_(local_param.view(-1))
                        # Zero pad region
                        if padded_numel > actual_numel:
                            buffer[offset + actual_numel:offset + padded_numel].zero_()

                # Fused broadcast
                dist.broadcast(buffer, src=None, group=self.replicate_group, group_src=src_rank)

                # Unpack: copy from buffer to params
                for p, offset, actual_numel, _ in param_offsets:
                    local_param = to_local_if_dtensor(p.data)
                    local_param.view(-1).copy_(buffer[offset:offset + actual_numel])

    def _broadcast_muon_params_fused(self) -> None:
        """Fused broadcast for muon params."""
        self._broadcast_params_fused(is_muon=True)

    def _broadcast_adamw_params_fused(self) -> None:
        """Fused broadcast for adamw params."""
        self._broadcast_params_fused(is_muon=False)

    def _release_broadcast_buffers(self) -> None:
        """Release broadcast buffers to save memory after step completes."""
        for key in list(self.replicate_broadcast_buffers.keys()):
            buffer = self.replicate_broadcast_buffers.pop(key)
            # Resize to 0 to release memory
            buffer.untyped_storage().resize_(0)
            del buffer

    def sync_state_for_checkpoint(self) -> None:
        """Synchronize optimizer state across replicate group for checkpoint saving.

        This method should be called before saving checkpoint to ensure all ranks
        have complete state dict. In HSDP scenario, only assigned ranks have
        optimizer state for each parameter. This method broadcasts state from
        assigned ranks to all ranks.

        Usage:
            optimizer.sync_state_for_checkpoint()
            torch.save(optimizer.state_dict(), 'checkpoint.pt')
        """
        if self.replicate_size <= 1:
            return

        # Sync muon state (muon_buffer)
        self._broadcast_state_fused(is_muon=True)

        # Sync adamw state (adamw_exp_avg, adamw_exp_avg_sq)
        self._broadcast_state_fused(is_muon=False)

    def _broadcast_state_fused(self, is_muon: bool) -> None:
        """Fused broadcast for optimizer state with 512-byte alignment.

        Args:
            is_muon: True for muon state (muon_buffer), False for adamw state (adamw_exp_avg, adamw_exp_avg_sq)
        """
        if self.replicate_size <= 1:
            return

        device = torch.cuda.current_device()
        ALIGNMENT = 512  # bytes

        # State keys for each type
        if is_muon:
            state_keys = ["muon_buffer"]
        else:
            state_keys = ["adamw_exp_avg", "adamw_exp_avg_sq"]

        for group_key, group in enumerate(self.param_groups):
            if group.get("use_muon", False) != is_muon:
                continue

            assignment = self.replicate_param_assignment.get(group_key, {})
            if not assignment:
                continue

            # Group params by (src_rank, dtype)
            rank_dtype_params = defaultdict(list)
            for p, src_rank in assignment.items():
                # Get dtype from state if exists, otherwise from param
                if p in self.state and len(self.state[p]) > 0:
                    first_key = state_keys[0]
                    if first_key in self.state[p]:
                        dtype = self.state[p][first_key].dtype
                    else:
                        dtype = p.data.dtype
                else:
                    dtype = p.data.dtype
                rank_dtype_params[(src_rank, dtype)].append(p)

            # Process each (src_rank, dtype) combination
            for (src_rank, dtype), params in rank_dtype_params.items():
                if not params:
                    continue

                # For each state key, broadcast separately
                for state_key in state_keys:
                    self._broadcast_single_state_key(
                        params, src_rank, dtype, state_key, device, ALIGNMENT
                    )

    def _broadcast_single_state_key(self, params, src_rank, dtype, state_key, device, ALIGNMENT):
        """Broadcast a single state key for a list of params.

        Args:
            params: List of parameters to broadcast state for
            src_rank: Source rank that has the state
            dtype: Data type of the state tensor
            state_key: Key in state dict (e.g., "muon_buffer", "adamw_exp_avg")
            device: CUDA device
            ALIGNMENT: Byte alignment for padding
        """
        element_size = torch.tensor([], dtype=dtype, device=device).element_size()
        alignment_elements = ALIGNMENT // element_size

        # Calculate total size with padding
        param_offsets = []
        total_size = 0

        for p in params:
            # Get state tensor size (use param size as reference)
            local_param = to_local_if_dtensor(p.data)
            actual_numel = local_param.numel()
            padded_numel = ((actual_numel + alignment_elements - 1) // alignment_elements) * alignment_elements
            param_offsets.append((p, total_size, actual_numel, padded_numel))
            total_size += padded_numel

        if total_size == 0:
            return

        # Create buffer
        buffer = torch.empty(total_size, dtype=dtype, device=device)

        # Pack: copy state to buffer (with padding)
        if self.replicate_rank == src_rank:
            for p, offset, actual_numel, padded_numel in param_offsets:
                if p in self.state and state_key in self.state[p]:
                    state_tensor = to_local_if_dtensor(self.state[p][state_key])
                    buffer[offset:offset + actual_numel].copy_(state_tensor.view(-1))
                else:
                    buffer[offset:offset + actual_numel].zero_()
                # Zero pad region
                if padded_numel > actual_numel:
                    buffer[offset + actual_numel:offset + padded_numel].zero_()

        # Fused broadcast
        dist.broadcast(buffer, src=None, group=self.replicate_group, group_src=src_rank)

        # Unpack: copy from buffer to state
        for p, offset, actual_numel, _ in param_offsets:
            local_param = to_local_if_dtensor(p.data)

            # Initialize state if not exists
            if p not in self.state:
                self.state[p] = {}

            # Create state tensor if not exists
            if state_key not in self.state[p]:
                self.state[p][state_key] = torch.zeros_like(local_param)

            state_tensor = to_local_if_dtensor(self.state[p][state_key])
            state_tensor.view(-1).copy_(buffer[offset:offset + actual_numel])

    def _update_adamw_params(self) -> None:
        for group_key, group in enumerate(self.param_groups):
            if group.get("use_muon", False):
                continue

            step = group.get('step', 0) + 1
            group['step'] = step
            lr = group['lr']
            weight_decay = group['weight_decay']
            beta1, beta2 = group['adamw_betas']
            eps = group['adamw_eps']

            bias_correction1 = 1 - beta1 ** step
            bias_correction2 = 1 - beta2 ** step
            scale = bias_correction1 / (bias_correction2 ** 0.5)
            decay_factor = 1.0 - lr * weight_decay

            params = group["params"]

            # Distribute params across replicate group for HSDP optimization
            if self.replicate_size > 1:
                # Filter to only process params assigned to current rank
                assignment = self.replicate_param_assignment[group_key]
                params = [p for p in params if assignment.get(p, -1) == self.replicate_rank]

            for p in params:
                g = p.grad
                if g is None:
                    continue

                state = self.state[p]
                if len(state) == 0:
                    state['adamw_exp_avg'] = zeros_like_state(g, self.use_bf16_optimizer_states)
                    state['adamw_exp_avg_sq'] = zeros_like_state(g, self.use_bf16_optimizer_states)

                buf1 = state['adamw_exp_avg']
                buf2 = state['adamw_exp_avg_sq']

                buf1 = to_local_if_dtensor(buf1)
                buf2 = to_local_if_dtensor(buf2)
                p = to_local_if_dtensor(p)
                g = to_local_if_dtensor(g)

                g_corr = adamw_momentum_update(
                    buf1, buf2, g, beta1, beta2, eps, self.use_bf16_optimizer_states)

                p.data.mul_(decay_factor)
                p.data.add_(g_corr, alpha=-lr / scale)

        # Fused broadcast for adamw params
        self._broadcast_adamw_params_fused()

    def _build_parameter_distributed_infos(self, group_inputs):
        """Build boundary information for slice ns_inputs."""
        p_key_list = list(group_inputs.keys())
        dp_size = self.dp_size

        if not hasattr(self, 'p_shape_infos'):
            self.p_shape_infos = {}
            self.p_numel_infos = {}
            self.p_pad_total_numel = {}
            self.p_pad_local_numel = {}

        self.p_shape_infos.update({p: [0] * dp_size for p in p_key_list if p not in self.p_shape_infos})
        self.p_numel_infos.update({p: [0] * dp_size for p in p_key_list if p not in self.p_numel_infos})
        self.p_pad_total_numel.update({p: 0 for p in p_key_list})
        self.p_pad_local_numel.update({p: 0 for p in p_key_list})

        for p in p_key_list:
            dp_dim_size = p.shape[0]
            ceil_size = math.ceil(dp_dim_size / dp_size)
            p_pad_full_shape = [dp_size * ceil_size] + list(p.shape[1:])
            p_pad_total_numel = math.prod(p_pad_full_shape)
            p_actual_total_numel = math.prod(p.shape)
            self.p_pad_total_numel[p] = p_pad_total_numel
            self.p_pad_local_numel[p] = p_pad_total_numel // dp_size

            for j in range(dp_size):
                p_local_start = min(p_pad_total_numel // dp_size * j, p_actual_total_numel)
                p_local_end = min(p_pad_total_numel // dp_size * (j + 1), p_actual_total_numel)
                self.p_shape_infos[p][j] = (p_local_start, p_local_end)
                self.p_numel_infos[p][j] = max(0, p_local_end - p_local_start)

    def _get_param_batches_by_memory(self, params: List[torch.nn.Parameter]) -> List[List[torch.nn.Parameter]]:
        """
        Group parameters by shape first, then batch by memory size.
        This ensures same-shape parameters are in the same batch for optimal merging.
        """
        max_numel_per_batch = 400 * 1024 * 1024 // self.dp_size

        # Step 1: Group parameters by their operational shape (consider muon_shape attribute)
        shape_groups = {}
        for p in params:
            # Get operational shape (same logic as in _apply_newtonschulz_update_optimized)
            if hasattr(p, 'muon_shape') and p.muon_shape is not None:
                origin_shape = tuple(p.muon_shape)
            else:
                origin_shape = tuple(p.shape)

            # Normalize to 3D for grouping (consistent with batch optimization logic)
            if len(origin_shape) == 2:
                viewed_shape = (1, origin_shape[0], origin_shape[1])
            elif len(origin_shape) == 3 and origin_shape[1] == 1:
                # Conv (A, 1, B) → view as (1, A, B)
                viewed_shape = (1, origin_shape[0], origin_shape[2])
            else:
                viewed_shape = origin_shape

            if viewed_shape not in shape_groups:
                shape_groups[viewed_shape] = []
            shape_groups[viewed_shape].append(p)

        # Step 2: Batch each shape group by memory size
        batches = []
        for _, shape_params in shape_groups.items():
            current_batch = []
            current_numel = 0

            for p in shape_params:
                numel = p.numel()
                if current_batch and current_numel + numel > max_numel_per_batch:
                    batches.append(current_batch)
                    current_batch = []
                    current_numel = 0

                current_batch.append(p)
                current_numel += numel

            if current_batch:
                batches.append(current_batch)

        return batches

    def _get_param_batches_alltoall(self, params: List[torch.nn.Parameter]) -> List[List[torch.nn.Parameter]]:
        """
        Parameter grouping strategy (AllToAll only):
        1. A parameter must be a multiple of dp_size and have sufficient memory to be allowed to be truncated before
           starting a new parameter.
        2. Orphan parameters that are not a multiple of dp_size at the end are forcibly added back to the previous
           parameter group to eliminate computational power bubbles!
        """
        params_with_idx = list(enumerate(params))
        sorted_with_idx = sorted(
            params_with_idx,
            key=lambda item: (self.p_pad_total_numel.get(item[1], item[1].numel()), item[0]),
            reverse=True
        )
        sorted_params = [item[1] for item in sorted_with_idx]

        max_numel_per_batch = 20 * 1024 * 1024
        dp_size = self.dp_size
        batches = []
        current_batch = []
        current_numel = 0

        if len(params) < dp_size:
            raise ValueError(f"For 'all_to_all', total parameters ({len(params)}) must be >= dp_size ({dp_size}). "
                             f"Please use 'all_gather' for this parameter group.")
        for p in sorted_params:
            numel = p.numel()

            if current_batch and len(current_batch) % dp_size == 0 and (current_numel + numel > max_numel_per_batch):
                batches.append(current_batch)
                current_batch = []
                current_numel = 0

            current_batch.append(p)
            current_numel += numel

        if current_batch:
            if len(batches) > 0:
                batches[-1].extend(current_batch)
            else:
                batches.append(current_batch)

        return batches

    def _launch_muon_batched_allgather_ns_update(self, param_batches: List[Dict], dp_groups, group_key):
        """
        Optimized version using reduce_scatter for update aggregation.

        Key optimization: Each rank only computes Newton-Schulz updates for batches
        assigned to it (batch_idx % dp_size == rank), reducing computation by (1 - 1/dp_size).

        Flow:
        1. AllGather ns_inputs for all batches (pipelined)
        2. Selectively compute Newton-Schulz for assigned batches only
        3. Use broad_cast to aggregate updates and apply to parameters
        """
        num_batches = len(param_batches)
        if num_batches == 0:
            return

        cur_rank = dist.get_rank(dp_groups)
        dp_size = dp_groups.size()

        # 1. Batch AllGather with pipelining (same as original)
        all_batch_outputs = {}

        def _issue_batch_allgather(idx):
            if idx >= num_batches:
                return None, None
            batch_dict = param_batches[idx]
            outputs, handles = self._launch_muon_allgather_comm(batch_dict, dp_groups, async_op=True)
            return handles, outputs

        curr_handles, curr_outputs = _issue_batch_allgather(0)

        for i in range(num_batches):
            if curr_handles is not None:
                for h in curr_handles:
                    if h is not None:
                        h.wait()

            next_handles, next_outputs = _issue_batch_allgather(i + 1)

            if curr_outputs is not None and i % dp_size == cur_rank:
                # Store outputs for later processing
                all_batch_outputs[i] = curr_outputs
            else:
                all_batch_outputs[i] = None

            curr_handles, curr_outputs = next_handles, next_outputs

        # 2. Selectively compute Newton-Schulz for assigned batches
        batch_update_maps = {}
        for batch_idx, batch_outputs in all_batch_outputs.items():
            if batch_idx % dp_size == cur_rank:
                # This rank is responsible for computing this batch
                update_map = self._apply_newtonschulz_update_optimized(
                    group_key, batch_outputs,
                    allgather_groups=dp_groups,
                    clear_inputs=True,
                    return_update_map=True,
                    skip_local_update=True
                )
                batch_update_maps[batch_idx] = update_map
            else:
                # Not responsible for this batch
                batch_update_maps[batch_idx] = None

        # 3. broad_cast to aggregate updates and apply
        self._broad_cast_batch_updates(param_batches, batch_update_maps, dp_groups, group_key)

    def _launch_muon_allgather_comm(self, group_inputs, dp_groups, async_op=False):
        """Allgather ns_inputs by Batch"""
        dtype = torch.bfloat16
        device = torch.cuda.current_device()
        ns_full_tensor = {}
        param_gather_handles = []
        cur_rank_in_dp = torch.distributed.get_rank(self.dp_group)
        dp_size = self.dp_size
        all_gather_dp_size = dp_groups.size()

        for p, ns_inputs in group_inputs.items():
            if HAVE_DTENSOR and not isinstance(p, DTensor):
                raise TypeError("Need DTensor")

            pad_full_numel = self.p_pad_total_numel[p] // dp_size * all_gather_dp_size
            pad_local_numel = self.p_pad_local_numel[p]

            output_tensor = torch.empty(pad_full_numel, dtype=dtype, device=device)
            input_tensor = torch.empty(pad_local_numel, dtype=dtype, device=device)

            local_numel = self.p_numel_infos[p][cur_rank_in_dp]
            input_tensor[0: local_numel].copy_(ns_inputs.view(-1))

            handle = dist.all_gather_into_tensor(
                output_tensor,
                input_tensor,
                group=dp_groups,
                async_op=async_op)

            ns_full_tensor[p] = output_tensor

            if async_op:
                param_gather_handles.append(handle)

        return ns_full_tensor, param_gather_handles

    def _apply_newtonschulz_update_optimized(self, group_key: int, full_ns_inputs: Dict, allgather_groups=None,
                                             clear_inputs=False, return_update_map=False, no_shard=False,
                                             skip_local_update=False):
        """
        Optimized and merged function for Newton-Schulz update.
        Inlines _compute_muon_update_step and _apply_final_param_update to reduce function call overhead.
        Uses direct dictionary iteration to avoid repeated lookups.
        Handles both sharded and non-sharded cases through p_shape_infos check.

        Args:
            skip_local_update: If True, skip applying the local parameter update. Used when
                the update will be applied later via reduce_scatter.
        """
        group = self.param_groups[group_key]
        if not group.get("use_muon", False):
            return None if return_update_map else None
        tp_world_size = dist.get_world_size(self.tp_group)
        dp_size = dist.get_world_size(self.dp_group)
        tp_rank = dist.get_rank(self.tp_group)
        lr = group["lr"]
        weight_decay = group["weight_decay"]
        ns_steps = group["ns_steps"]
        matched_adamw_rms = group["matched_adamw_rms"]
        device = torch.cuda.current_device()

        # Determine if we need to compute local slices for sharded parameters
        cur_rank_in_dp = torch.distributed.get_rank(self.dp_group) if not no_shard else None

        # Build update map if needed for all_to_all communication
        p_update_map = {} if return_update_map else None

        # ========== Unified 3D Batch Optimization ==========
        # Key idea: ALL parameters unified as 3D for batched Newton-Schulz
        # - 2D (A, B) → view as (1, A, B)
        # - 3D (A, B, C) → keep as is
        # - TP allgather executed BEFORE batching

        # 1. Pre-process: execute TP allgather if needed
        preprocessed_inputs = {}
        for p, ns_input_data in full_ns_inputs.items():
            full_numel = math.prod(p.shape)
            ns_input = ns_input_data[0: full_numel]
            origin_shape = p.shape
 
            # Handle no_shard case
            if no_shard:
                ns_input = ns_input_data
                local_p = to_local_if_dtensor(p)
                origin_shape = local_p.shape
 
            # Check for fsdp_expert_2d
            is_fsdp_expert_2d = getattr(p, 'muon_shape', None) is not None
            if is_fsdp_expert_2d:
                origin_shape = getattr(p, 'muon_shape', None)
 
            ns_input = ns_input.view(origin_shape)

            # TP allgather if needed (pre-processing)
            if self.mode != 'blockwise' and getattr(p, 'tensor_model_parallel', False):
                tp_split_dim = getattr(p, 'partition_dim', -1)
                if tp_split_dim != -1:
                    shards = [torch.empty_like(ns_input) for _ in range(tp_world_size)]
                    dist.all_gather(shards, ns_input, self.tp_group)
                    ns_input = torch.cat(shards, dim=tp_split_dim)
                    # Update origin_shape after TP gather
                    origin_shape = tuple(ns_input.shape)

            # Execute ns step via ns_shape
            if getattr(p, 'ns_shape', None) is not None:
                pre_ns_shape = origin_shape
                origin_shape = getattr(p, 'ns_shape')
            else:
                pre_ns_shape = None
            ns_input = ns_input.view(origin_shape)

            # Store preprocessed input (pre_ns_shape: shape before ns reshape, for restoring after NS)
            preprocessed_inputs[p] = (ns_input, origin_shape, pre_ns_shape)

        # 2. Group all parameters by their 3D shape for batching
        # shape_groups: {shape_3d -> [(p, ns_input, metadata), ...]}
        # metadata: origin_2d_shape for 2D weights, origin_conv_shape for Conv weights, None for normal 3D

        shape_groups = {}

        for p, (ns_input, origin_shape, pre_ns_shape) in preprocessed_inputs.items():
            # Classify by dimension
            if len(origin_shape) == 2:
                # 2D weight → view as (1, A, B)
                viewed_shape = (1, origin_shape[0], origin_shape[1])
                ns_input_3d = ns_input.unsqueeze(0)
                if viewed_shape not in shape_groups:
                    shape_groups[viewed_shape] = []
                shape_groups[viewed_shape].append((p, ns_input_3d, origin_shape, False, pre_ns_shape))

            elif len(origin_shape) == 3:
                if origin_shape[1] == 1:
                    # Conv weight (A, 1, B) → view as (1, A, B) for Newton-Schulz on (A, B)
                    # Key: transpose to enable Newton-Schulz on correct dimensions
                    viewed_shape = (1, origin_shape[0], origin_shape[2])  # (1, A, B)
                    ns_input_3d = ns_input.squeeze(1).unsqueeze(0)  # (A, 1, B) → (A, B) → (1, A, B)
                    if viewed_shape not in shape_groups:
                        shape_groups[viewed_shape] = []
                    shape_groups[viewed_shape].append((p, ns_input_3d, origin_shape, True, pre_ns_shape))
                else:
                    # Normal 3D weight → direct batching
                    if origin_shape not in shape_groups:
                        shape_groups[origin_shape] = []
                    shape_groups[origin_shape].append((p, ns_input, None, False, pre_ns_shape))

            else:
                # 1D or higher-dim: process individually (but should rarely happen)
                # Treat as single-element batch
                viewed_shape = (1,) + origin_shape
                ns_input_3d = ns_input.unsqueeze(0)
                if viewed_shape not in shape_groups:
                    shape_groups[viewed_shape] = []
                shape_groups[viewed_shape].append((p, ns_input_3d, origin_shape, False, pre_ns_shape))

        # ========== Unified Batch Processing ==========
        # Process all shape groups uniformly (no single-parameter special case)

        for shape_3d, param_list in shape_groups.items():
            # shape_3d: (A, B, C) for 3D or (1, A, B) for viewed 2D
            a_dim = shape_3d[0]  # First dimension for splitting

            # 1. Batch concatenation (unified batch processing, regardless of parameter count)
            ns_inputs_list = [item[1] for item in param_list]  # Extract ns_input
            merged_input = torch.cat(ns_inputs_list, dim=0)  # (N*A, B, C)

            # 2. Batch Newton-Schulz
            merged_update = zeropower_via_newtonschulz5(
                merged_input, steps=ns_steps, scaled_add_matmul=self.scaled_add_matmul
            )

            # 3. Split and apply results
            for i, (p, _, origin_shape, is_conv, pre_ns_shape) in enumerate(param_list):
                update = merged_update[i * a_dim: (i + 1) * a_dim]  # (A, B, C)

                # Restore original shape
                if is_conv:
                    # Conv weight: (1, A, B) → (A, 1, B) via transpose
                    update = update.squeeze(0)  # (1, A, B) → (A, B)
                    update = update.unsqueeze(1)  # (A, B) → (A, 1, B)
                    final_shape = origin_shape
                elif origin_shape is not None:
                    # 2D weight: (1, A, B) → (A, B)
                    update = update.squeeze(0)  # (1, A, B) → (A, B)
                    final_shape = origin_shape
                else:
                    # Normal 3D weight: keep as is
                    final_shape = shape_3d

                # Determine adjusted_lr based on shape
                if is_conv:
                    # Conv weight: use conv formula
                    adjusted_lr = adjust_lr_wd_for_muon_conv(lr, matched_adamw_rms, final_shape)
                else:
                    # Normal weight: use normal formula
                    adjusted_lr = adjust_lr_wd_for_muon(lr, matched_adamw_rms, final_shape)

                # Restore from ns_shape back to pre-ns original shape for tp_chunk
                if pre_ns_shape is not None:
                    update = update.view(pre_ns_shape)

                # Store or apply
                if return_update_map:
                    if self.mode != 'blockwise' and getattr(p, 'tensor_model_parallel', False):
                        tp_split_dim = getattr(p, 'partition_dim', -1)
                        if tp_split_dim != -1:
                            update = update.chunk(tp_world_size, dim=tp_split_dim)[tp_rank]
                    p_update_map[p] = {"update": update, "adjusted_lr": adjusted_lr}
                    
                elif not skip_local_update:
                    if self.mode != 'blockwise' and getattr(p, 'tensor_model_parallel', False):
                        tp_split_dim = getattr(p, 'partition_dim', -1)
                        if tp_split_dim != -1:
                            update = update.chunk(tp_world_size, dim=tp_split_dim)[tp_rank]
                    # Apply update directly
                    update_flat = update.reshape(-1)
                    if not no_shard:
                        local_start, local_end = self.p_shape_infos[p][cur_rank_in_dp]
                        update_to_apply = update_flat[local_start: local_end]
                    else:
                        update_to_apply = update_flat
                    local_param = to_local_if_dtensor(p.data)
                    update_to_apply = update_to_apply.view(local_param.shape)
                    local_param.mul_(1 - lr * weight_decay)
                    local_param.add_(update_to_apply, alpha=-adjusted_lr)

        # Clean up inputs if requested
        if clear_inputs:
            for p in list(full_ns_inputs.keys()):
                if p in full_ns_inputs:
                    full_ns_inputs[p] = None
                    del full_ns_inputs[p]
        return p_update_map if return_update_map else None

    def _broad_cast_batch_updates(self, param_batches: List[Dict], batch_update_maps: Dict,
                                       dp_groups, group_key: int):
        """
        Use reduce_scatter to aggregate updates from all batches and apply to parameters.

        This is part of the reduce-scatter optimization where each rank only computes
        updates for batches assigned to it (batch_idx % dp_size == rank), then aggregates
        all updates via reduce_scatter.

        Args:
            param_batches: List of batch dictionaries, each mapping param -> ns_input
            batch_update_maps: Dict mapping batch_idx -> update_map (or None if not computed)
            dp_groups: The data parallel process group
            group_key: Index of the parameter group
        """
        cur_rank = dist.get_rank(dp_groups)
        dp_size = dp_groups.size()
        group = self.param_groups[group_key]
        lr = group["lr"]
        weight_decay = group["weight_decay"]
        device = torch.cuda.current_device()

        # Collect all unique parameters across all batches
        all_params = list((p for batch_dict in param_batches for p in batch_dict))

        # ========== Batched AllReduce for adjusted_lr ==========
        # Pack all adjusted_lr values into a single tensor and perform one all_reduce
        # instead of performing all_reduce for each parameter separately
        num_params = len(all_params)
        if num_params == 0:
            return

        # Build mapping from param to index
        param_to_idx = {p: i for i, p in enumerate(all_params)}

        # Create batched lr tensor: [num_params]
        batched_lr_tensor = torch.zeros(num_params, dtype=torch.float64, device=device)

        # Fill the tensor with adjusted_lr values from ranks that computed them
        # Use broadcast semantics to avoid precision loss from all_reduce(SUM)
        # Each batch has a compute_rank that broadcasts its adjusted_lr values
        for p in all_params:
            param_batch_idx = next((i for i, bd in enumerate(param_batches) if p in bd), None)
            if param_batch_idx is None:
                continue

            compute_rank = param_batch_idx % dp_size
            if cur_rank == compute_rank:
                if batch_update_maps.get(param_batch_idx) is not None and p in batch_update_maps[param_batch_idx]:
                    idx = param_to_idx[p]
                    batched_lr_tensor[idx] = batch_update_maps[param_batch_idx][p]["adjusted_lr"]

        # Use broadcast instead of all_reduce to preserve precision
        # Collect all unique compute_ranks across all batches
        all_compute_ranks = set()
        for i, _ in enumerate(param_batches):
            all_compute_ranks.add(i % dp_size)

        # For each compute_rank, broadcast its portion of batched_lr_tensor
        for compute_rank in all_compute_ranks:
            # Get indices of params belonging to batches with this compute_rank
            indices_to_broadcast = []
            for i, batch_dict in enumerate(param_batches):
                if i % dp_size == compute_rank:
                    for p in batch_dict:
                        if p in param_to_idx:
                            indices_to_broadcast.append(param_to_idx[p])

            if not indices_to_broadcast:
                continue

            # Broadcast the relevant portion from compute_rank to all ranks
            # Build a tensor with only the values to broadcast
            broadcast_tensor = torch.zeros(len(indices_to_broadcast), dtype=torch.float64, device=device)
            if cur_rank == compute_rank:
                for local_idx, global_idx in enumerate(indices_to_broadcast):
                    broadcast_tensor[local_idx] = batched_lr_tensor[global_idx]

            dist.broadcast(broadcast_tensor, src=None, group=dp_groups, async_op=False, group_src=compute_rank)

            # Copy received values back to batched_lr_tensor
            for local_idx, global_idx in enumerate(indices_to_broadcast):
                batched_lr_tensor[global_idx] = broadcast_tensor[local_idx]

        # Convert to CPU list once to avoid repeated .item() calls in the loop
        adjusted_lr_list = batched_lr_tensor.cpu().tolist()

        # Now apply updates using the batched lr values
        for p in all_params:
            # Find which batch this parameter belongs to
            # (each param belongs to exactly one batch due to _get_param_batches_by_memory)
            param_batch_idx = next((i for i, bd in enumerate(param_batches) if p in bd), None)
            if param_batch_idx is None:
                continue

            # Determine which rank is responsible for computing this parameter's update
            compute_rank = param_batch_idx % dp_size
            update_numel = self.p_pad_total_numel[p]
            output_numel = (1, update_numel // dp_size)

            # 1. Get adjusted_lr from the pre-computed list
            idx = param_to_idx[p]
            adjusted_lr = adjusted_lr_list[idx]

            # 2. Broadcast the full update tensor from compute_rank
            # compute_rank has the full update, broadcasts it to all ranks
            # Each rank then extracts its own shard
            # This avoids the reduce operation in reduce_scatter, preserving precision

            # Prepare the full update tensor to broadcast
            if cur_rank == compute_rank and batch_update_maps.get(param_batch_idx) is not None \
               and p in batch_update_maps[param_batch_idx]:
                update = batch_update_maps[param_batch_idx][p]["update"]
                full_update_tensor = update.view(-1).contiguous()  # Flatten to 1D
            else:
                full_update_tensor = torch.zeros(update_numel, dtype=torch.bfloat16, device=device)
            # Broadcast the full update from compute_rank to all ranks
            dist.broadcast(full_update_tensor, src=None, group=dp_groups, async_op=False, group_src=compute_rank)

            # Each rank extracts its own shard
            shard_size = update_numel // dp_size
            shard_start = cur_rank * shard_size
            shard_end = shard_start + shard_size
            output_tensor = full_update_tensor[shard_start:shard_end]
            # 3. Apply the update to local parameter
            local_param = to_local_if_dtensor(p.data)
            local_param.mul_(1 - lr * weight_decay)
            output_tensor = output_tensor.view(local_param.shape)
            local_param.add_(output_tensor, alpha=-adjusted_lr)