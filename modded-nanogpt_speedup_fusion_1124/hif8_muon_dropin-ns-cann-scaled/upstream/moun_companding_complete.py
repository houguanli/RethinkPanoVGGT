# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.

from typing import Tuple, Dict, List, Optional
import logging
import torch
import math
import numpy as np
from collections import defaultdict
import torch.distributed as dist
from pangu.training.global_vars import get_args
from pangu.core.utils import to_local_if_dtensor
from pangu.logger import log_single_rank

try:
    from hyper_parallel import DTensor, Shard
    HAVE_DTENSOR = True
except ImportError:
    HAVE_DTENSOR = False

import os

from .hif8_optimizer_state_companding import (
    quantize_hif8_momentum,
    dequantize_hif8_momentum,
)

# copy from https://github.com/KellerJordan/Muon/tree/master
def zeropower_via_newtonschulz5(G, steps):
    """
    Matrix orthogonalization using Newton-Schulz iteration (matrix zeroth power).
    Derived from optimized iterative coefficients for numerical stability and convergence.

    Args:
        G: Input matrix/tensor to orthogonalize
        steps: Number of Newton-Schulz iteration steps to run

    Returns:
        Orthogonalized tensor with the same shape as input
    """
    X = G
    if G.size(-2) > G.size(-1):
        X = X.mT

    X = X / (torch.norm(X, dim=[-2, -1], keepdim=True) + 1e-7)

    coeffs = [
        (4.0848, -6.8946, 2.9270),
        (3.9505, -6.3029, 2.6377),
        (3.7418, -5.5913, 2.3037),
        (2.8769, -3.1427, 1.2046),
        (2.8366, -3.0525, 1.2012),
    ]
    for a, b, c in coeffs[:steps]:
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X

    if G.size(-2) > G.size(-1):
        X = X.mT
    return X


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


class Muon(torch.optim.Optimizer):
    """
    Muon - MomentUm Orthogonalized by Newton-schulz
    Muon internally runs standard SGD-momentum, and then performs an orthogonalization post-
    processing step, in which each 2D parameter's update is replaced with the nearest orthogonal
    matrix. To efficiently orthogonalize each update, we use a Newton-Schulz iteration.
    """

    def __init__(self, param_groups, lr=2e-2, weight_decay=0.1,
                 matched_adamw_rms=0.2, momentum=0.95, nesterov=True, ns_steps=5,
                 adamw_betas=(0.95, 0.95), adamw_eps=1e-8, mode='blockwise',
                 virtual_allocator=None):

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

        # ============================================================
        # HiF8 Muon persistent-state quantization
        # 不改变 gradient / momentum / Nesterov 的计算 dtype。
        # ============================================================

        def _env_flag(name: str, default: str = "0") -> bool:
            return os.getenv(name, default).strip().lower() in (
                "1", "true", "yes", "on"
            )


        self.use_hif8_muon_state = _env_flag(
            "HIF8_MUON_STATE",
            "0",
        )

        self.hif8_muon_group_size = int(
            os.getenv(
                "HIF8_MUON_GROUP_SIZE",
                "32",
            )
        )

        self.hif8_muon_warmup_steps = int(
            os.getenv(
                "HIF8_MUON_WARMUP_STEPS",
                "0",
            )
        )

    def enable_distributed_mode(self, tp_group, dist_metas, gbuf_bucket_boundary_map):
        """Initialize Muon parallel info"""
        self.distributed_mode = True
        self.tp_group = tp_group
        self.dist_metas = dist_metas
        self.gbuf_bucket_boundary_map = gbuf_bucket_boundary_map

    def _update_muon_momentum(
        self,
    ) -> Dict[
        Tuple[int, int],
        Dict[torch.nn.Parameter, torch.Tensor]
    ]:
        """
        Build Muon Newton-Schulz inputs locally.

        HiF8 mode ONLY changes persistent momentum storage:

            baseline:
                muon_buffer

            HiF8:
                muon_buffer_q
                muon_buffer_scale

        Momentum / Nesterov arithmetic keeps the original Muon dtype.
        """

        # ============================================================
        # 原版逻辑：distributed / non-distributed
        # ============================================================
        if self.distributed_mode:
            gbuf_bucket_p_ns_map = {
                key: {}
                for key in self.gbuf_bucket_boundary_map.keys()
            }
        else:
            gbuf_bucket_p_ns_map = {
                "Full": {}
            }

        # ============================================================
        # Parameter groups
        # ============================================================
        for group in self.param_groups:

            if not group.get("use_muon", False):
                continue

            # --------------------------------------------------------
            # 直接使用原版已有的 optimizer-group step。
            #
            # 不再额外维护 self._hif8_muon_step。
            # --------------------------------------------------------
            step = group.get("step", 0) + 1
            group["step"] = step

            momentum = group["momentum"]
            params = group["params"]

            for p in params:

                g = p.grad

                if g is None:
                    raise ValueError(
                        "Gradient cannot be None"
                    )

                if not (
                    self.distributed_mode
                    or g.dim() >= 2
                ):
                    raise ValueError(
                        "In non-distributed mode, "
                        "gradient must have dimension >= 2"
                    )

                state = self.state[p]

                in_hif8_warmup = (
                    self.use_hif8_muon_state
                    and step <= self.hif8_muon_warmup_steps
                )

                # ====================================================
                # Case 1
                #
                # HiF8 开启，但还处于 warmup。
                # ====================================================
                if in_hif8_warmup:

                    if self.virtual_allocator is not None:
                        raise RuntimeError(
                            "HiF8 Muon state currently does not support "
                            "virtual_allocator."
                        )

                    # -----------------------------------------------
                    # 完全保持 baseline：
                    #
                    # state dtype = g.dtype
                    # -----------------------------------------------
                    if "muon_buffer" not in state:
                        state["muon_buffer"] = torch.zeros_like(g)

                    buf = state["muon_buffer"]

                    # -----------------------------------------------
                    # 完全保持 baseline momentum
                    # -----------------------------------------------
                    buf.mul_(momentum).add_(g)

                    # -----------------------------------------------
                    # 完全保持 baseline Nesterov
                    # -----------------------------------------------
                    g_for_ns = (
                        g.add(buf, alpha=momentum)
                        if group["nesterov"]
                        else buf
                    )

                    # baseline 本来就是这里转 BF16
                    ns_input = g_for_ns.bfloat16()

                    # -----------------------------------------------
                    # 最后一个 warmup step 完成后：
                    #
                    # baseline muon_buffer
                    #          ↓
                    # HiF8 q + scale
                    # -----------------------------------------------
                    if step == self.hif8_muon_warmup_steps:
                        
                        # ============================================================
                        # DEBUG: 只选一个较大的 Muon tensor 保存 baseline shadow
                        #
                        # shadow 此时是量化前真正的 baseline momentum B_t。
                        # 它以后只用于比较，不参与真实训练。
                        # ============================================================
                        if (
                            not hasattr(self, "_hif8_shadow_param")
                            and p.numel() >= 1_000_000
                        ):
                            self._hif8_shadow_param = p
                            self._hif8_shadow_buf = buf.detach().clone()
                    
                            print(
                                "[HIF8 SHADOW INIT]",
                                f"step={step}",
                                f"shape={tuple(buf.shape)}",
                                f"numel={buf.numel()}",
                                f"dtype={buf.dtype}",
                                flush=True,
                            )
                        
                        q, scale = quantize_hif8_momentum(
                            buf,
                            group_size=self.hif8_muon_group_size,
                        )

                        state["muon_buffer_q"] = q
                        state["muon_buffer_scale"] = scale

                        # 下一 step 不再长期保存原始 buffer
                        del state["muon_buffer"]

                # ====================================================
                # Case 2
                #
                # HiF8 steady state
                #
                # persistent:
                #     q + scale
                #
                # compute:
                #     仍恢复成 baseline dtype 后，
                #     按原始 Muon 做 momentum / Nesterov。
                # ====================================================
                elif self.use_hif8_muon_state:

                    if self.virtual_allocator is not None:
                        raise RuntimeError(
                            "HiF8 Muon state currently does not support "
                            "virtual_allocator."
                        )

                    # -----------------------------------------------
                    # warmup_steps == 0 的情况
                    #
                    # 原版第一次 state 是 zeros_like(g)
                    # 所以这里也必须从同样的 zero state 开始。
                    # -----------------------------------------------
                    if "muon_buffer_q" not in state:

                        init_buf = torch.zeros_like(g)

                        q, scale = quantize_hif8_momentum(
                            init_buf,
                            group_size=self.hif8_muon_group_size,
                        )

                        state["muon_buffer_q"] = q
                        state["muon_buffer_scale"] = scale

                        del init_buf

                    # -----------------------------------------------
                    # persistent HiF8 state
                    #         ↓
                    # reconstructed momentum
                    # -----------------------------------------------
                    buf = dequantize_hif8_momentum(
                        state["muon_buffer_q"],
                        state["muon_buffer_scale"],
                        g.shape,
                    )

                    # =================================================
                    # 只允许“state storage”发生变化。
                    # =================================================
                    if buf.dtype != g.dtype:
                        buf = buf.to(dtype=g.dtype)

                    buf.mul_(momentum).add_(g)

                    # ============================================================
                    # DEBUG: 跟踪一个 tensor 的 HiF8 momentum drift
                    # ============================================================
                    if (
                        hasattr(self, "_hif8_shadow_param")
                        and p is self._hif8_shadow_param
                    ):
                    
                        # --------------------------------------------------------
                        # shadow 永远按原版 baseline Muon 更新：
                        #
                        # B_t = momentum * B_{t-1} + g_t
                        #
                        # 不 quantize，不 dequantize。
                        # --------------------------------------------------------
                        shadow = self._hif8_shadow_buf
                        shadow.mul_(momentum).add_(g)
                    
                        ref = shadow.float()
                        cur = buf.float()
                    
                        diff = cur - ref
                    
                        rel_l2 = (
                            diff.norm()
                            / (ref.norm() + 1e-12)
                        )
                    
                        norm_ratio = (
                            cur.norm()
                            / (ref.norm() + 1e-12)
                        )
                    
                        cosine = torch.nn.functional.cosine_similarity(
                            cur.reshape(-1),
                            ref.reshape(-1),
                            dim=0,
                        )
                    
                        radial_bias = (
                            (diff * ref).sum()
                            / (ref.square().sum() + 1e-12)
                        )
                    
                            
                    g_for_ns = (
                        g.add(buf, alpha=momentum)
                        if group["nesterov"]
                        else buf
                    )

                    # ============================================================
                    # DEBUG: 比较真正进入 Newton-Schulz 之前的 Nesterov input
                    # ============================================================
                    if (
                        hasattr(self, "_hif8_shadow_param")
                        and p is self._hif8_shadow_param
                    ):
                    
                        shadow = self._hif8_shadow_buf
                    
                        # baseline 对应的 Nesterov input
                        shadow_g_for_ns = (
                            g.add(shadow, alpha=momentum)
                            if group["nesterov"]
                            else shadow
                        )
                    
                        cur_ns = g_for_ns.float()
                        ref_ns = shadow_g_for_ns.float()
                    
                        ns_diff = cur_ns - ref_ns
                    
                        ns_rel_l2 = (
                            ns_diff.norm()
                            / (ref_ns.norm() + 1e-12)
                        )
                    
                        ns_cosine = torch.nn.functional.cosine_similarity(
                            cur_ns.reshape(-1),
                            ref_ns.reshape(-1),
                            dim=0,
                        )
                    
                        if (
                            step <= self.hif8_muon_warmup_steps + 10
                            or step % 50 == 0
                        ):
                            print(
                                "[HIF8 NS DRIFT]",
                                f"step={step}",
                                f"rel_l2={ns_rel_l2.item():.8e}",
                                f"cosine={ns_cosine.item():.8e}",
                                flush=True,
                            )

                    ns_input = g_for_ns.bfloat16()

                    # -----------------------------------------------
                    # 只把 UPDATED momentum state 压回 HiF8
                    #
                    # NS input 不量化
                    # gradient 不量化
                    # parameter 不量化
                    # -----------------------------------------------
                    new_q, new_scale = quantize_hif8_momentum(
                        buf,
                        group_size=self.hif8_muon_group_size,
                    )

                    # group_size 固定，因此 shape 固定
                    state["muon_buffer_q"].copy_(new_q)
                    state["muon_buffer_scale"].copy_(new_scale)

                    # 当前 FP state 只是计算 temporary
                    del buf
                    del g_for_ns
                    del new_q
                    del new_scale

                # ====================================================
                # Case 3
                #
                # HiF8 完全关闭。
                #
                # ====================================================
                else:

                    if "muon_buffer" not in state:

                        if self.virtual_allocator is not None:
                            state["muon_buffer"] = (
                                self.virtual_allocator.create(g)
                            )
                        else:
                            state["muon_buffer"] = (
                                torch.zeros_like(g)
                            )

                    buf = state["muon_buffer"]

                    buf.mul_(momentum).add_(g)

                    g_for_ns = (
                        g.add(buf, alpha=momentum)
                        if group["nesterov"]
                        else buf
                    )

                    ns_input = g_for_ns.bfloat16()

                # ====================================================
                # 以下全部原版逻辑，一个字都不要改变
                # ====================================================
                key = "Full"

                if self.distributed_mode:

                    meta = self.dist_metas[p]

                    gbuf_idx = meta.gbuf_index
                    bucket_idx = meta.bucket_index

                    key = (
                        gbuf_idx,
                        bucket_idx,
                    )

                if key not in gbuf_bucket_p_ns_map:
                    gbuf_bucket_p_ns_map[key] = {}

                gbuf_bucket_p_ns_map[key][p] = ns_input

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

                # TP gather if needed
                if tp_split_dim != -1:
                    tp_world_size = dist.get_world_size(self.tp_group)
                    tp_rank = dist.get_rank(self.tp_group)
                    shards = [torch.empty_like(ns_input) for _ in range(tp_world_size)]
                    dist.all_gather(shards, ns_input, self.tp_group)
                    ns_input = torch.cat(shards, dim=tp_split_dim)

                # Reshape if needed
                if ns_shape is not None:
                    origin_shape = ns_input.shape
                    ns_input = ns_input.view(ns_shape)

                # Newton-Schulz update
                if len(ns_input.shape) == 3 and ns_input.shape[1] == 1:
                    update = zeropower_via_newtonschulz5(ns_input.squeeze(1), steps=ns_steps).unsqueeze(1)
                    adjusted_lr = adjust_lr_wd_for_muon_conv(lr, matched_adamw_rms, ns_input.shape)
                else:
                    update = zeropower_via_newtonschulz5(ns_input, steps=ns_steps)
                    adjusted_lr = adjust_lr_wd_for_muon(lr, matched_adamw_rms, ns_input.shape)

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

                # Weight decay and apply update
                p.data.mul_(1 - lr * weight_decay)
                p.data.add_(update, alpha=-adjusted_lr)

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
                        state['adamw_exp_avg'] = torch.zeros_like(g)
                        state['adamw_exp_avg_sq'] = torch.zeros_like(g)

                buf1 = state['adamw_exp_avg']
                buf2 = state['adamw_exp_avg_sq']
                buf1.lerp_(g, 1 - beta1)
                buf2.lerp_(g.square(), 1 - beta2)

                g_corr = buf1 / (eps + buf2.sqrt())
                bias_correction1 = 1 - beta1 ** step
                bias_correction2 = 1 - beta2 ** step
                scale = bias_correction1 / bias_correction2 ** 0.5

                p.data.mul_(1 - lr * weight_decay)
                p.data.add_(g_corr, alpha=-lr / scale)

    def step(self) -> None:
        """Perform one optimization step with async communication pipeline."""
        # Step 1: Build Muon NS inputs locally
        gbuf_bucket_p_ns_map = self._update_muon_momentum()

        if not self.distributed_mode:
            self._apply_newtonschulz_update_per_buffer(None, gbuf_bucket_p_ns_map["Full"])
            self._update_adamw_params()
            return

        # Step 2: Pipeline async communication and NS updates
        bucket_keys = list(gbuf_bucket_p_ns_map.keys())
        num_buckets = len(bucket_keys)

        if num_buckets == 0:
            self._update_adamw_params()
            return

        # Pipeline: launch -> wait & complete -> launch -> wait & complete -> ...
        prev_ctx = None

        for i, buffer_key in enumerate(bucket_keys):
            buffer_key = bucket_keys[i]

            # Launch current buffer's communication (async, overlaps with previous NS computation)
            ctx = self._prepare_comm_context(buffer_key, gbuf_bucket_p_ns_map[buffer_key])
            if ctx.comm_type == 'all_gather':
                self._launch_allgather_comm(ctx)
            else:
                self._launch_alltoall_comm(ctx)

            # Wait for previous communication to complete
            if prev_ctx is not None:
                if prev_ctx.handle is not None:
                    prev_ctx.handle.wait()
                    prev_ctx.handle = None

                # Complete previous communication
                if prev_ctx.comm_type == 'all_gather':
                    full_ns_inputs = self._complete_allgather_comm(prev_ctx)
                elif prev_ctx.comm_type == 'all_to_all':
                    full_ns_inputs = self._complete_alltoall_comm(prev_ctx)
                else:
                    raise ValueError("Error comm type in muon, abort!")

                # Apply Newton-Schulz update for previous buffer (while current comm runs in background)
                prev_buffer_key = bucket_keys[i - 1]
                self._apply_newtonschulz_update_per_buffer(prev_buffer_key, full_ns_inputs)

            prev_ctx = ctx

        # Handle last buffer's completion
        if prev_ctx is not None:
            if prev_ctx.handle is not None:
                prev_ctx.handle.wait()
                prev_ctx.handle = None

            if prev_ctx.comm_type == 'all_gather':
                full_ns_inputs = self._complete_allgather_comm(prev_ctx)
            elif prev_ctx.comm_type == 'all_to_all':
                full_ns_inputs = self._complete_alltoall_comm(prev_ctx)
            else:
                raise ValueError("Error comm type in Muon.")

            last_buffer_key = bucket_keys[-1]
            self._apply_newtonschulz_update_per_buffer(last_buffer_key, full_ns_inputs)

        # Step 3: Update AdamW parameters
        self._update_adamw_params()

        if self.virtual_allocator is not None:
            self.print_swap_flag = not hasattr(self, "print_swap_flag")
            self.virtual_allocator.print_swap_size(self.print_swap_flag)


class FsdpMuon(torch.optim.Optimizer):
    """
    Muon - MomentUm Orthogonalized by Newton-schulz
    Optimized: Batched LR synchronization to remove broadcast latency loop.
    """

    def __init__(self, param_groups, data_parallel_group, tp_group, lr=2e-2, weight_decay=0.1,
                 matched_adamw_rms=0.2, momentum=0.95, nesterov=True, ns_steps=5,
                 adamw_betas=(0.95, 0.95), adamw_eps=1e-8, mode='blockwise'):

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

        self.group_inputs_batches_cache = {}
        self.un_shard_group_inputs_batches_cache = {}
        self.replicate_param_assignment = {}
        self.replicate_broadcast_buffers = {}
        try:
            args = get_args()
            self.comm_strategy = args.muon_fsdp_comm_strategy
        except ImportError:
            self.comm_strategy = 'all_gather'
        if self.comm_strategy == "mixed":
            self._init_mixed_groups()

        # Initialize replicate group for HSDP optimization
        self._init_replicate_group()

        log_single_rank(logging.INFO,
            f"The communication strategy of the FsdpMuon optimizer is {self.comm_strategy}", rank=0)

    def _init_mixed_groups(self):
        import pangu.distributed.parallel_state as pangu_ps

        intra_dp_cp_group = pangu_ps.get_group("hsdp_intra_dp_cp")
        intra_expt_dp_group = pangu_ps.get_group("hsdp_intra_expert_dp")
        if self.dp_group == intra_dp_cp_group:
            self.muon_outer_dp_group = pangu_ps.get_muon_fsdp_inter_dp_parallel_group()
            self.muon_inner_dp_group = pangu_ps.get_muon_fsdp_intra_dp_parallel_group()
        elif self.dp_group == intra_expt_dp_group:
            self.muon_outer_dp_group = pangu_ps.get_muon_fsdp_expert_inter_dp_parallel_group()
            self.muon_inner_dp_group = pangu_ps.get_muon_fsdp_expert_intra_edp_parallel_group()

        self.muon_outer_dp_size = self.muon_outer_dp_group.size()
        self.muon_inner_dp_size = self.muon_inner_dp_group.size()

    def _init_replicate_group(self):
        """Initialize replicate group for HSDP optimization.

        In HSDP scenario, when dp_group is the PGC hsdp_intra_dp_cp group,
        the inter group represents the replicate domain where weights are duplicated.
        """
        import pangu.distributed.parallel_state as pangu_ps

        self.replicate_group = None
        self.replicate_size = 1
        self.replicate_rank = 0

        # Check DP scenario
        intra_dp_cp_group = pangu_ps.get_group("hsdp_intra_dp_cp")
        if self.dp_group == intra_dp_cp_group:
            inter_group = pangu_ps.get_group("hsdp_inter_dp_cp", check_initialized=False)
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
        if self.dp_group == intra_expt_dp_group:
            inter_expt_group = pangu_ps.get_group("hsdp_inter_expert_dp", check_initialized=False)
            if inter_expt_group is not None:
                self.replicate_group = inter_expt_group
                self.replicate_size = inter_expt_group.size()
                self.replicate_rank = torch.distributed.get_rank(inter_expt_group)
                log_single_rank(
                    logging.INFO,
                    f"FsdpMuon: Using inter partial expert DP group for replicate distribution. "
                    f"replicate_size={self.replicate_size}, replicate_rank={self.replicate_rank}",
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
                    state["muon_buffer"] = torch.zeros_like(g)
                buf = state["muon_buffer"]
                buf.mul_(momentum).add_(g)
                g = g.add(buf, alpha=momentum) if group['nesterov'] else buf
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
                    state['adamw_exp_avg'] = torch.zeros_like(g)
                    state['adamw_exp_avg_sq'] = torch.zeros_like(g)

                buf1 = state['adamw_exp_avg']
                buf2 = state['adamw_exp_avg_sq']

                buf1 = to_local_if_dtensor(buf1)
                buf2 = to_local_if_dtensor(buf2)
                p = to_local_if_dtensor(p)
                g = to_local_if_dtensor(g)

                buf1.lerp_(g, 1 - beta1)
                buf2.lerp_(g.square(), 1 - beta2)
                g_corr = buf1 / (eps + buf2.sqrt())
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
            merged_update = zeropower_via_newtonschulz5(merged_input, steps=ns_steps)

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

    def _launch_muon_all_to_all_comm(self, group_inputs, group_key, async_op=False):
        """Delegating Fwd communication and preprocessing entirely to a dedicated communication stream."""
        dtype = torch.bfloat16
        device = torch.cuda.current_device()
        cur_rank_in_dp = dist.get_rank(self.dp_group)
        p_key_list = list(group_inputs.keys())
        dp_size = self.dp_size
        p_nums = len(p_key_list)

        if not self.first_step_done:
            if getattr(self, 'dp_rank_p_map', None) is None:
                self.p_rank_map = defaultdict(dict)
                self.dp_rank_p_map = {}
                self.dispatch_matrix = {}
                self.un_dispatch_matrix = {}

            self.dp_rank_p_map[group_key] = defaultdict(list)
            idx = 0
            while idx < p_nums:
                for i in range(dp_size):
                    if idx >= p_nums:
                        break
                    p = p_key_list[idx]
                    self.p_rank_map[group_key][p] = i
                    self.dp_rank_p_map[group_key][i].append(p)
                    idx += 1

            self.dispatch_matrix[group_key] = [[0] * dp_size for _ in range(dp_size)]
            for i, p_lists in self.dp_rank_p_map[group_key].items():
                for j in range(dp_size):
                    size = 0
                    for p in p_lists:
                        p_local_size = self.p_numel_infos[p][j]
                        size += p_local_size
                    self.dispatch_matrix[group_key][i][j] = size
            self.un_dispatch_matrix[group_key] = np.array(self.dispatch_matrix[group_key]).T.tolist()

        if not hasattr(self, 'comm_stream'):
            self.comm_stream = torch.cuda.Stream()

        self.comm_stream.wait_stream(torch.cuda.current_stream())

        with torch.cuda.stream(self.comm_stream):
            send_tensor_list = [torch.empty(0, dtype=dtype, device=device)] * dp_size
            for rank, p_lists in self.dp_rank_p_map[group_key].items():
                if not p_lists:
                    continue
                p_ns_inputs = []
                for p in p_lists:
                    local_ns = group_inputs[p]
                    p_ns_inputs.append(local_ns.view(-1))
                send_tensor_list[rank] = torch.cat(p_ns_inputs)

            recv_tensor_list = [None for _ in range(dp_size)]
            cur_recv_list = self.dispatch_matrix[group_key][cur_rank_in_dp]
            for i, recv_size in enumerate(cur_recv_list):
                recv_tensor_list[i] = torch.empty(recv_size, dtype=dtype, device=device)

            fwd_work = torch.distributed.all_to_all(
                recv_tensor_list,
                send_tensor_list,
                group=self.dp_group,
                async_op=True)

            p_ns_inputs_lists_map = {p: [0] * dp_size for p in self.dp_rank_p_map[group_key][cur_rank_in_dp]}
            for i, output_tensors in enumerate(recv_tensor_list):
                start = 0
                for p in self.dp_rank_p_map[group_key][cur_rank_in_dp]:
                    local_numel = self.p_numel_infos[p][i]
                    p_ns_inputs_lists_map[p][i] = output_tensors[start: start + local_numel]
                    start += local_numel

        return fwd_work, p_ns_inputs_lists_map, send_tensor_list, recv_tensor_list

    def _update_muon_param_all_to_all(self, group_key: str, original_group_key: int, p_update_map, async_op=False):
        """Allows communication streams to intelligently wait for computation streams without disturbing the CPU."""
        dtype = torch.bfloat16
        device = torch.cuda.current_device()
        group = self.param_groups[original_group_key]
        cur_rank_in_dp = dist.get_rank(self.dp_group)
        if not group.get("use_muon", False):
            return None, None, None, None, None

        dp_size = self.dp_size

        if not hasattr(self, 'comm_stream'):
            self.comm_stream = torch.cuda.Stream()

        self.comm_stream.wait_stream(torch.cuda.current_stream())

        with torch.cuda.stream(self.comm_stream):
            send_tensor_list = [torch.empty(0, dtype=dtype, device=device)] * dp_size
            for i in range(dp_size):
                sub_tensor_list = []
                for p, update_infos in p_update_map.items():
                    update = update_infos["update"]
                    p_shape_infos = self.p_shape_infos[p]
                    p_start, p_end = p_shape_infos[i]
                    sub_tensor_list.append(update.reshape(-1)[p_start: p_end])
                if sub_tensor_list:
                    send_tensor_list[i] = torch.cat(sub_tensor_list)

            recv_tensor_list = [None for _ in range(dp_size)]
            cur_recv_list = self.un_dispatch_matrix[group_key][cur_rank_in_dp]
            for i, size in enumerate(cur_recv_list):
                recv_tensor_list[i] = torch.empty(size, dtype=dtype, device=device)

            bwd_work = torch.distributed.all_to_all(
                recv_tensor_list,
                send_tensor_list,
                group=self.dp_group,
                async_op=True)

            local_param_update_map = {}
            for i, recv_tensors in enumerate(recv_tensor_list):
                start = 0
                for p in self.dp_rank_p_map[group_key][i]:
                    p_local_size = self.p_numel_infos[p][cur_rank_in_dp]
                    local_param_update_map[p] = recv_tensors[start: start + p_local_size]
                    start += p_local_size

        lr_map = self._sync_lrs_batched(
            group["params"], p_update_map, self.p_rank_map[group_key], self.dp_group
        )

        return bwd_work, local_param_update_map, lr_map, send_tensor_list, recv_tensor_list

    def _launch_muon_mixed_allgather_all_to_all_comm(self, group_inputs, group_key, async_op=False):
        dtype = torch.bfloat16
        device = torch.cuda.current_device()
        cur_rank_in_intra_dp = dist.get_rank(self.muon_inner_dp_group)
        cur_rank_in_inter_dp = dist.get_rank(self.muon_outer_dp_group)

        dp_size = self.dp_size
        outer_dp_size = self.muon_outer_dp_size
        inner_dp_size = self.muon_inner_dp_size

        p_nums = len(p_key_list)
        if p_nums < inner_dp_size:
            raise ValueError("Nums < dp_size, allgather is recommend.")

        if not self.first_step_done:
            p_key_list = list(group_inputs.keys())
            p_nums = len(p_key_list)

            if getattr(self, 'dp_rank_p_map', None) is None:
                self.p_rank_map = defaultdict(dict)
                self.dp_rank_p_map = {}
                self.allgather_dp_matrtix = {}
                self.dispatch_matrix = {}
                self.un_dispatch_matrix = {}

            self.dp_rank_p_map[group_key] = defaultdict(list)
            idx = 0
            while idx < p_nums:
                for i in range(inner_dp_size):
                    if idx >= p_nums:
                        break
                    p = p_key_list[idx]
                    self.p_rank_map[group_key][p] = i
                    self.dp_rank_p_map[group_key][i].append(p)
                    idx += 1

            self._build_parameter_distributed_infos(group_inputs)

            self.allgather_dp_matrtix[group_key] = [[0] * outer_dp_size for _ in range(inner_dp_size)]
            for i in range(inner_dp_size):
                for j in range(outer_dp_size):
                    self.allgather_dp_matrtix[group_key][i][j] = j * inner_dp_size + i

            self.dispatch_matrix[group_key] = [[0] * inner_dp_size for _ in range(inner_dp_size)]
            un_dispatch_matrix = [[0] * inner_dp_size for _ in range(inner_dp_size)]
            for i, p_lists in self.dp_rank_p_map[group_key].items():
                for k in range(outer_dp_size):
                    for j in range(inner_dp_size):
                        size = 0
                        idx = k * inner_dp_size + j
                        for p in p_lists:
                            p_local_szie = self.p_numel_infos[p][idx]
                            size += p_local_szie
                        if k == cur_rank_in_inter_dp:
                            un_dispatch_matrix[i][j] += size
                        self.dispatch_matrix[group_key][i][j] += size
            self.un_dispatch_matrix[group_key] = np.array(un_dispatch_matrix).T.tolist()

        cur_outputs, allgather_handle = self._launch_muon_allgather_comm(
            group_inputs=group_inputs,
            dp_groups=self.muon_outer_dp_group,
            async_op=async_op
        )

        send_tensor_list = [None for _ in range(inner_dp_size)]
        for inner_rank, p_lists in self.dp_rank_p_map[group_key].items():
            p_ns_inputs = []
            for k in range(outer_dp_size):
                allgather_rank = self.allgather_dp_matrtix[group_key][cur_rank_in_intra_dp][k]
                for p in p_lists:
                    pad_local_nueml = self.p_pad_local_numel[p]
                    pad_start, pad_end = pad_local_nueml * k, pad_local_nueml * (k + 1)
                    pad_local_ns = cur_outputs[p][pad_start: pad_end]
                    local_numel = self.p_numel_infos[p][allgather_rank]
                    local_ns = pad_local_ns[0: local_numel]
                    p_ns_inputs.append(local_ns.view(-1))
            cat_ns_inputs = torch.cat(p_ns_inputs)
            send_tensor_list[inner_rank] = cat_ns_inputs

        recv_tensor_list = [None for _ in range(inner_dp_size)]
        cur_recv_list = self.dispatch_matrix[group_key][cur_rank_in_intra_dp]
        for i, recv_size in enumerate(cur_recv_list):
            recv_tensor_list[i] = torch.empty(recv_size, dtype=dtype, device=device)

        a2a_handle = torch.distributed.all_to_all(
            output_tensor_list=recv_tensor_list,
            input_tensor_list=send_tensor_list,
            group=self.muon_inner_dp_group,
            async_op=async_op
        )

        ns_full_tensor = {}
        p_ns_inputs_lists_map = {p: [0] * dp_size for p in self.dp_rank_p_map[group_key][cur_rank_in_intra_dp]}
        for i, output_tensors in enumerate(recv_tensor_list):
            start = 0
            for k in range(outer_dp_size):
                idx = k * inner_dp_size + i
                for p in self.dp_rank_p_map[group_key][cur_rank_in_intra_dp]:
                    local_numel = self.p_numel_infos[p][idx]
                    p_ns_inputs_lists_map[p][idx] = output_tensors[start: start + local_numel]
                    start += local_numel

        for p, ns_inputs_list in p_ns_inputs_lists_map.items():
            cat_tensor = torch.cat(ns_inputs_list)
            ns_full_tensor[p] = cat_tensor

        return allgather_handle, a2a_handle, ns_full_tensor

    def _update_muon_mixed_param_all_to_all(self, group_key: int, p_update_map, async_op=False):
        dtype = torch.bfloat16
        device = torch.cuda.current_device()
        group = self.param_groups[group_key]

        cur_rank_in_dp = dist.get_rank(self.dp_group)
        cur_rank_in_intra_dp = dist.get_rank(self.muon_inner_dp_group)
        cur_rank_in_inter_dp = dist.get_rank(self.muon_outer_dp_group)
        inner_dp_size = self.muon_inner_dp_size

        if not group.get("use_muon", False):
            return

        send_tensor_list = [None] * inner_dp_size
        for i in range(inner_dp_size):
            sub_tensor_list = []
            idx = cur_rank_in_inter_dp * inner_dp_size + i
            for p, update_infos in p_update_map.items():
                update = update_infos["update"]
                p_shape_infos = self.p_shape_infos[p]
                p_start, p_end = p_shape_infos[idx]
                sub_tensor_list.append(update.reshape(-1)[p_start: p_end])
            send_tensor_list[i] = torch.cat(sub_tensor_list)

        recv_tensor_list = [None for _ in range(inner_dp_size)]
        cur_recv_list = self.un_dispatch_matrix[group_key][cur_rank_in_intra_dp]
        for i, size in enumerate(cur_recv_list):
            recv_tensor_list[i] = torch.empty(size, dtype=dtype, device=device)

        torch.distributed.all_to_all(
            output_tensor_list=recv_tensor_list,
            input_tensor_list=send_tensor_list,
            group=self.muon_inner_dp_group,
            async_op=async_op
        )

        local_param_update_map = {}
        for i, recv_tensors in enumerate(recv_tensor_list):
            start = 0
            idx = cur_rank_in_dp
            for p in self.dp_rank_p_map[group_key][i]:
                p_local_size = self.p_numel_infos[p][idx]
                local_param_update_map[p] = recv_tensors[start: start + p_local_size]
                start += p_local_size

        lr_map = self._sync_lrs_batched(
            group["params"], p_update_map, self.p_rank_map[group_key], self.muon_inner_dp_group
        )

        self._apply_updates_from_shard_maps(group, local_param_update_map, lr_map)

    def _step_fsdp_muon_with_allgather(self, group_p_ns_map: Dict) -> None:
        group_keys = list(group_p_ns_map.keys())
        if not group_keys:
            return

        for group_key in group_keys:
            group_inputs = group_p_ns_map.get(group_key)
            if not group_inputs:
                continue

            if not self.first_step_done:
                self._build_parameter_distributed_infos(group_inputs)
                param_keys = list(group_inputs.keys())
                self.group_inputs_batches_cache[group_key] = self._get_param_batches_by_memory(param_keys)

            batches_keys = self.group_inputs_batches_cache.get(group_key, [list(group_inputs.keys())])

            param_batches = []
            for batch_keys in batches_keys:
                batch_dict = {p: group_inputs[p] for p in batch_keys if p in group_inputs}
                if batch_dict:
                    param_batches.append(batch_dict)

            if param_batches:
                self._launch_muon_batched_allgather_ns_update(param_batches, self.dp_group, group_key)

    def _step_fsdp_muon_with_mixed_allgather_all_to_all(self, fsdp_group_p_ns_map: Dict) -> None:
        group_keys = list(fsdp_group_p_ns_map.keys())
        num_buckets = len(group_keys)
        if num_buckets == 0:
            return
        for _, group_key in enumerate(group_keys):
            allgather_handle, a2a_handle, cur_outputs = self._launch_muon_mixed_allgather_all_to_all_comm(
                group_inputs=fsdp_group_p_ns_map[group_key],
                group_key=group_key,
                async_op=False
            )
            allgather_groups = self.muon_outer_dp_group
            p_update_map = self._apply_newtonschulz_update_optimized(group_key, cur_outputs, allgather_groups,
                                                                     return_update_map=True)
            cur_output_order = list(cur_outputs.keys())
            reordered_p_update_map = {p: p_update_map[p] for p in cur_output_order if p in p_update_map}
            self._update_muon_mixed_param_all_to_all(group_key, reordered_p_update_map, async_op=False)

    def _step_fsdp_muon_with_all_to_all(self, fsdp_group_p_ns_map: Dict) -> None:
        """Use streams to achieve asynchronous performance optimization."""
        group_keys = list(fsdp_group_p_ns_map.keys())
        if len(group_keys) == 0:
            return

        for original_group_key in group_keys:
            group_inputs = fsdp_group_p_ns_map[original_group_key]
            if not group_inputs:
                continue

            param_keys = list(group_inputs.keys())

            if not self.first_step_done:
                self._build_parameter_distributed_infos(group_inputs)
                self.group_inputs_batches_cache[original_group_key] = self._get_param_batches_alltoall(param_keys)

            batches = self.group_inputs_batches_cache.get(original_group_key, [param_keys])

            prev_bwd_event = None
            prev_update_args = None
            prev_bwd_send_tensors = None
            prev_bwd_recv_tensors = None

            sub_key_0 = f"{original_group_key}_b0"
            batch_0_inputs = {p: group_inputs[p] for p in batches[0]}

            fwd_event, fwd_map, fwd_s, fwd_r = self._launch_muon_all_to_all_comm(
                group_inputs=batch_0_inputs,
                group_key=sub_key_0,
                async_op=True
            )

            for i in range(len(batches)):
                cur_fwd_s, cur_fwd_r = fwd_s, fwd_r

                if fwd_event is not None:
                    fwd_event.wait()

                cur_outputs = {}
                if fwd_map is not None:
                    for p, ns_inputs_list in fwd_map.items():
                        cur_outputs[p] = torch.cat(ns_inputs_list)

                if i + 1 < len(batches):
                    sub_key_next = f"{original_group_key}_b{i + 1}"
                    batch_next_inputs = {p: group_inputs[p] for p in batches[i + 1]}
                    fwd_event, fwd_map, fwd_s, fwd_r = self._launch_muon_all_to_all_comm(
                        group_inputs=batch_next_inputs,
                        group_key=sub_key_next,
                        async_op=True
                    )
                else:
                    fwd_event, fwd_map, fwd_s, fwd_r = None, None, None, None

                p_update_map = self._apply_newtonschulz_update_optimized(
                    group_key=original_group_key,
                    full_ns_inputs=cur_outputs,
                    return_update_map=True
                )
                cur_output_order = list(cur_outputs.keys())
                reordered_p_update_map = {p: p_update_map[p] for p in cur_output_order if p in p_update_map}

                if prev_bwd_event is not None:
                    prev_bwd_event.wait()
                    self._apply_updates_from_shard_maps(*prev_update_args)
                    prev_bwd_send_tensors = None
                    prev_bwd_recv_tensors = None

                prev_bwd_event, local_update_map, lr_map, bwd_s, bwd_r = self._update_muon_param_all_to_all(
                    group_key=f"{original_group_key}_b{i}",
                    original_group_key=original_group_key,
                    p_update_map=reordered_p_update_map,
                    async_op=True
                )

                group = self.param_groups[original_group_key]
                prev_update_args = (group, local_update_map, lr_map)
                prev_bwd_send_tensors = bwd_s
                prev_bwd_recv_tensors = bwd_r

            if prev_bwd_event is not None:
                prev_bwd_event.wait()
                self._apply_updates_from_shard_maps(*prev_update_args)

    def step(self, ) -> None:
        """Update parameter with grad."""
        comm_strategy: str = self.comm_strategy

        # Initialize replicate param assignment on first step (only once)
        if not self.first_step_done and self.replicate_size > 1:
            for group_key, group in enumerate(self.param_groups):
                if group_key not in self.replicate_param_assignment:
                    self.replicate_param_assignment[group_key] = self._assign_params_by_size(group["params"])

        un_shard_group_p_ns_map, fsdp_group_p_ns_map = self._update_muon_momentum()

        group_keys = list(un_shard_group_p_ns_map.keys())
        for _, group_key in enumerate(group_keys):
            group_inputs = un_shard_group_p_ns_map[group_key]

            # Sub-batch group_inputs by p.numel() to reduce memory peak
            # Only compute sub-batches once on first step, then cache
            MAX_COUNT_PER_BATCH = 400 * 1024 * 1024  # 200M elements per batch

            if not self.first_step_done:
                # Build sub-batches for this group_key on first step
                p_list = list(group_inputs.keys())
                sub_batches = []
                current_batch = []
                current_count = 0

                for p in p_list:
                    p_count = p.numel()
                    if current_batch and current_count + p_count > MAX_COUNT_PER_BATCH:
                        # Current batch full, start new batch
                        sub_batches.append(current_batch)
                        current_batch = [p]
                        current_count = p_count
                    else:
                        current_batch.append(p)
                        current_count += p_count

                if current_batch:
                    sub_batches.append(current_batch)

                # Cache the sub-batches for this group_key
                self.un_shard_group_inputs_batches_cache[group_key] = sub_batches
            else:
                # Use cached sub-batches
                sub_batches = self.un_shard_group_inputs_batches_cache.get(group_key, [list(group_inputs.keys())])

            # Process each sub-batch to reduce memory peak
            for sub_batch in sub_batches:
                sub_group_inputs = {p: group_inputs[p] for p in sub_batch if p in group_inputs}
                if sub_group_inputs:
                    self._apply_newtonschulz_update_optimized(group_key, sub_group_inputs,
                                                              return_update_map=False, no_shard=True)

        if comm_strategy == "all_gather":
            self._step_fsdp_muon_with_allgather(fsdp_group_p_ns_map)
        elif comm_strategy == "all_to_all":
            self._step_fsdp_muon_with_all_to_all(fsdp_group_p_ns_map)
        elif comm_strategy == "mixed":
            self._step_fsdp_muon_with_mixed_allgather_all_to_all(fsdp_group_p_ns_map)
        else:
            raise ValueError(f"Unknown communication strategy: {comm_strategy}.")

        # Fused broadcast for muon params
        self._broadcast_muon_params_fused()

        self._update_adamw_params()
        self.first_step_done = True

        # Release broadcast buffers to save memory
        self._release_broadcast_buffers()
