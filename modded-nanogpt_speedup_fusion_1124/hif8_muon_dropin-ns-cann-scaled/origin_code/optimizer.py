# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

"""Megatron optimizer."""

from abc import ABC, abstractmethod
import copy
from logging import getLogger
import math
from typing import Any, Callable, Dict, List, Optional, Tuple, Union, Iterable
import warnings

import torch

from PanGu.distributed.parallel_state import get_group
from PanGu.models.transformer.pangu_module import param_is_not_shared
from PanGu.monitor.config_logger import has_config_logger_enabled, log_config_to_disk
from PanGu.utils.core_utils import get_pg_rank, multi_tensor_applier, multi_tensor_scale
from PanGu.optimizer.clip_grads import clip_grad_by_total_norm_fp32, count_zeros_fp32, get_grad_norm_fp32
from PanGu.optimizer.grad_scaler import MegatronGradScaler
from PanGu.optimizer.optimizer_config import OptimizerConfig
from PanGu.distributed.tensor_parallel.layers import (
    copy_tensor_model_parallel_attributes,
    param_is_not_tensor_parallel_duplicate,
)
from PanGu.high_availability.elastic_training.tft_update_manager import TFTUpdateManager
from PanGu.hyper_parallel import DTensor
from PanGu.high_availability.dist_checkpointing.dtensor_converter import (
    get_param_dtensors_with_id,
    local_shard_tensor,
)
from PanGu.training.global_vars import get_args
from PanGu.distributed.data_parallel.fully_sharded_data_parallel import get_shard_range
from PanGu.models.low_precision.tensor import MXFP8Tensor, QuantizedTensor
from PanGu.high_availability.dist_checkpointing.split_tensor import SplitTensorInfo, build_split_map
from PanGu.hyper_parallel.core.distributed_checkpoint import CHUNK_INFO
import PanGu.monitor.anomaly_monitor as anomaly_monitor

logger = getLogger(__name__)


def _zero_grad_group_helper(
        group: List[torch.nn.Parameter],
        set_to_none: bool,
        use_decoupled_grad: bool = False
):
    """
    Zero out the gradient for a group of parameters.
    Note: copied from torch.optim.optimizer.
    """
    for param in group:
        grad_attr = "decoupled_grad" if use_decoupled_grad else "grad"
        if hasattr(param, grad_attr) and getattr(param, grad_attr) is not None:
            if set_to_none:
                setattr(param, grad_attr, None)
            else:
                grad_obj = getattr(param, grad_attr)
                if grad_obj.grad_fn is not None:
                    grad_obj.detach_()
                else:
                    grad_obj.requires_grad_(False)
                grad_obj.zero_()


def _multi_tensor_copy_this_to_that(
        this: List[torch.Tensor],
        that: List[torch.Tensor],
        overflow_buf: Optional[torch.Tensor] = None
):
    """
    Use multi-tensor-applier to copy values from one list to another.
    We don't have a bfloat16 implementation so for now if the overflow_buf
    is not provided, we default back to simple loop copy to be compatible
    with bfloat16.
    """
    if overflow_buf is not None:
        overflow_buf.fill_(0)
        # Scaling with factor `1.0` is equivalent to copy.
        multi_tensor_applier(multi_tensor_scale, overflow_buf, [this, that], 1.0)
    else:
        for this_, that_ in zip(this, that):
            that_.copy_(this_)


param_group_identifier_keys = ('wd_mult', 'lr_mult', 'is_expert_parallel', 'is_decoupled_lr')


def _get_required_optimizer_state(dict_, key):
    val = dict_.get(key, None)
    if val is None:
        raise KeyError(f"{key} not found in optim_state")
    return val


def _log_recovery_state_meta(optimizer, tag):
    if not callable(getattr(optimizer, "recovery_state_meta", None)):
        return
    try:
        count, total_bytes, _ = optimizer.recovery_state_meta()
    except Exception as e:
        logger.info(
            "[step-recovery] rank=%s %s recovery_state_meta failed: %s",
            torch.distributed.get_rank() if torch.distributed.is_initialized() else -1,
            tag, e)
        return
    logger.info(
        "[step-recovery] rank=%s %s recovery_state_tensors count=%s total_bytes=%s",
        torch.distributed.get_rank() if torch.distributed.is_initialized() else -1,
        tag, count, total_bytes)


def zeros_like_state(param, use_bf16_optimizer_states):
    """Create a zero-initialized tensor matching the parameter's shape and memory format.

    In O2 optimizer mode, the tensor is created in bfloat16 dtype for memory efficiency.
    Otherwise, the param's native dtype is used.
    """
    if not use_bf16_optimizer_states:
        return torch.zeros_like(param, memory_format=torch.preserve_format)
    return torch.zeros_like(
        param, dtype=torch.bfloat16, memory_format=torch.preserve_format
    )


class MegatronOptimizer(ABC):
    """
    Base class for all Megatron optimizers.

    Args:
        optimizer (torch.optim.Optimizer): base optimizer such as Adam or SGD.
        config (OptimizerConfig): configuration object for optimizer.
        init_state_fn (Callable, optional): function to initialize state in the optimizer.
    """

    def __init__(
            self,
            optimizer: torch.optim.Optimizer,
            config: OptimizerConfig,
            init_state_fn: Callable = lambda x: None,
    ):
        """Input optimizer is the base optimizer (e.g., Adam)."""
        self.optimizer = optimizer
        if self.optimizer is None:
            warnings.warn(
                f"WARNING: there is no optimizer on RANK {torch.distributed.get_rank()}. "
                "This may be expected if you have frozen sub-models."
            )
        self.config = config
        self.init_state_fn = init_state_fn
        self.replica_info = None

    def get_parameters(self) -> List[torch.nn.Parameter]:
        """
        Get list of parameters wrapped in optimizer.
        """
        params = []
        if hasattr(self.optimizer, 'param_groups'):
            for param_group in self.optimizer.param_groups:
                for param in param_group['params']:
                    params.append(param)
        return params

    def get_tp_rank_for_grad_stats(self) -> int:
        """TP rank used for grad/param statistics dedup."""
        return get_pg_rank(getattr(self, 'tensor_parallel_group', None))

    def get_main_grads_for_grad_norm(self) -> List[torch.Tensor]:
        """
        Get main_grads that should be taken into account to compute the grad norm.
        Filter parameters based on:
          - grad should not be None.
          - parameter should not be shared (i.e., grads shouldn't be double counted while
            computing norms).
          - should not be a replica due to tensor model parallelism.
        """
        params = self.get_parameters()
        tp_rank = self.get_tp_rank_for_grad_stats()
        grads_for_norm = []
        for param in params:
            if self.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8:
                grad = param.decoupled_grad if hasattr(param, "decoupled_grad") else None
            else:
                grad = param.grad
            grad_not_none = grad is not None
            is_not_shared = param_is_not_shared(param)
            is_not_tp_duplicate = param_is_not_tensor_parallel_duplicate(param, tp_rank=tp_rank)
            if grad_not_none and is_not_shared and is_not_tp_duplicate:
                grads_for_norm.append(grad)

        return grads_for_norm

    def get_grad_stats_parallel_group(self) -> torch.distributed.ProcessGroup:
        """Process group for reducing gradient statistics (num_zeros & norm).

        The two most common cases are:
        - Non-distributed optimizer (default): Return the model-parallel group.
        - Distributed optimizer (overridden in distrib_optimizer.py): Return the entire world.
        """
        if hasattr(self, 'model_parallel_group'):
            warnings.warn(
                "WARNING: `optimizer.model_parallel_group` deprecated and renamed to "
                "`optimizer.grad_stats_parallel_group`. The previous name will be "
                "removed in a future release."
            )
            self.grad_stats_parallel_group = self.model_parallel_group
            delattr(self, "model_parallel_group")
            return self.grad_stats_parallel_group
        if hasattr(self, 'grad_stats_parallel_group'):
            return self.grad_stats_parallel_group
        return get_group("tp_pp")

    @abstractmethod
    def prepare_grads(self) -> bool:
        """Pre-processing gradients before the optimizer step, returns whether inf/nan is found."""
        return False

    @abstractmethod
    def step_with_ready_grads(self) -> bool:
        """Step the optimizer with ready gradients, return successful."""
        return True

    @torch.no_grad()
    def get_grad_norm(self):
        """Compute and return grad norm."""
        grads_for_norm = self.get_main_grads_for_grad_norm()
        total_norm = get_grad_norm_fp32(
            grads_for_norm,
            grad_stats_parallel_group=self.get_grad_stats_parallel_group(),
            grad_norm_fp64=self.config.grad_norm_fp64,
        )
        return total_norm

    def clip_grad_norm(self, clip_grad: float) -> float:
        """Compute and return grad norm, also clip grads."""
        params = self.get_parameters()
        if params:
            grads_for_norm = self.get_main_grads_for_grad_norm()
        else:
            grads_for_norm = []
        grad_norm = get_grad_norm_fp32(
            grads_for_norm,
            grad_stats_parallel_group=self.get_grad_stats_parallel_group(),
            grad_norm_fp64=self.config.grad_norm_fp64,
        )

        if params:
            clip_grad_by_total_norm_fp32(
                params,
                clip_grad,
                grad_norm,
                self.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8,
            )
        return grad_norm

    def count_zeros(self) -> float:
        """Count number of zeros in model's gradients."""
        params = self.get_parameters()
        return count_zeros_fp32(
            params,
            grad_stats_parallel_group=self.get_grad_stats_parallel_group(),
            use_decoupled_grad=self.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8,
            tp_rank=self.get_tp_rank_for_grad_stats(),
        )

    @abstractmethod
    def zero_grad(self, set_to_none: bool = True):
        """Zero gradients and prepare for next forward pass."""
        pass

    @abstractmethod
    def get_loss_scale(self) -> torch.Tensor:
        """
        Get current loss scale factor.
        NOTE: The output should be a CUDA tensor of size 1.
        """
        pass

    def scale_loss(self, loss: torch.Tensor) -> torch.Tensor:
        """Simple scaling."""
        return self.get_loss_scale() * loss

    @abstractmethod
    def reload_model_params(self, state_dict=None):
        """Refreshes any internal state from the current model parameters.
        Call whenever the parameters are changed outside of the optimizer.
        For example, when we load a model from a checkpoint  without loading
        the optimizer, the model parameters are updated but for fp16 optimizer
        with main parameters, the main parameters need to also be updated.

        Args:
            state_dict (dict, optional): When it is not None, we use the params
                from the input state_dict to initialize the main params, instead
                of using the model params for initialization. This is useful when
                the precision of the model params is lower than that of the params
                from the state dict, as it allows the main params to be more accurate.
        """
        pass

    @abstractmethod
    def state_dict(self):
        """Return state_dict."""
        pass

    @abstractmethod
    def load_state_dict(self, state_dict):
        """Load pass-in `state_dict`."""
        pass

    def _ordered_unique_params(self) -> list:
        """Deduplicated parameters in ``param_groups`` traversal order.

        PyTorch assigns ``state_dict()["state"][i]`` to the *i*-th unique
        parameter in the order that parameters first appear in ``param_groups``.
        """
        seen: set[int] = set()
        ordered: list = []
        for group in self.param_groups:
            for p in group['params']:
                pid = id(p)
                if pid not in seen:
                    seen.add(pid)
                    ordered.append(p)
        return ordered

    # --- internal helpers for dtensor_state_dict ---

    def _pre_dtensor_state_dict(self) -> None:
        """Pre-processing before building DTensor state dict.

        Subclasses override for custom logic (e.g. syncing Muon state
        across FSDP ranks).
        """

    def _supports_split_optimizer_state(self) -> bool:
        """Whether this optimizer can expose split DCP targets for fused params."""
        return True

    def _state_key(self, param_fqn: str, ref_dt: Any, p: torch.nn.Parameter) -> str:
        """Return the state-dict key for a parameter.

        Subclasses override for alternative naming (e.g. logic_rank suffix).
        """
        return param_fqn

    def _check_param(self, p: torch.nn.Parameter, ref_dt: Any) -> None:
        """Validate parameter against its reference DTensor.

        Subclasses override for alternative validation (e.g. Range check).
        """
        p_shape = p.local_shape if isinstance(p, DTensor) else p.shape
        if ref_dt.local_shape != p_shape:
            raise ValueError(
                f"Parameter has shape "
                f"{tuple(p.local_shape) if isinstance(p, DTensor) else tuple(p.shape)}, "
                f"but paired DTensor has local shape {tuple(ref_dt.local_shape)}. "
                f"They must be consistent."
            )

    def _build_slot(self, idx: int, p: torch.nn.Parameter, ref_dt: Any, opt_sd: dict) -> dict:
        """Build the slot dict for one parameter's optimizer state.

        Subclasses override to change wrapping (e.g. ChunkInfo instead of DTensor).
        """
        slot_out: dict = {}
        for k, v in opt_sd['state'][idx].items():
            if isinstance(v, DTensor):
                v = local_shard_tensor(v)
            if not torch.is_tensor(v):
                slot_out[k] = v
            else:
                if tuple(v.shape) != tuple(ref_dt.local_shape):
                    raise ValueError(
                        f"Optimizer state tensor {k!r} at index {idx} has shape "
                        f"{tuple(v.shape)} but parameter shape is "
                        f"{tuple(ref_dt.local_shape)}."
                    )
                slot_out[k] = DTensor.from_local(
                    local_shard_tensor(v), ref_dt.device_mesh, ref_dt.placements,
                )
        return slot_out

    def _build_split_slot(self, opt_state: dict, split_entry: SplitTensorInfo) -> dict:
        """Build an optimizer slot dict that mirrors a model split view.

        The optimizer does not know GLU/MoE semantics.  It only reuses the
        model-provided local slice and ChunkInfo, which keeps dense dim0, MoE
        dim2 and flattened bias layouts on the same path.
        """
        slot_out: dict = {}
        local_slices = split_entry.local_slices
        parent_view_shape = split_entry.parent_view_shape
        chunk_info = split_entry.chunk_info
        expected_shape = tuple(split_entry.local_shape)
        for k, v in opt_state.items():
            if isinstance(v, DTensor):
                v = local_shard_tensor(v)
            if not torch.is_tensor(v):
                slot_out[k] = v
                continue
            # Some parent params are stored flat but the model split was taken
            # from a semantic view, e.g. MoE bias1 as [expert, fused_ffn].
            base = v.view(parent_view_shape) if parent_view_shape is not None else v
            view = base[local_slices]
            if tuple(view.shape) != expected_shape:
                raise ValueError(
                    f"Split optimizer state tensor {k!r} has split shape {tuple(view.shape)}, "
                    f"expected {expected_shape}."
                )
            setattr(view, CHUNK_INFO, chunk_info)
            slot_out[k] = view
        return slot_out

    def postprocess_dcp_loaded_state_dict(self, state_dict: dict) -> dict:
        """Convert transient split DCP optimizer state back to native optimizer format.

        DCP has already copied tensor payloads into the split views, which
        share storage with the real optimizer tensors.  This method only fixes
        the Python state_dict structure so torch optimizer load_state_dict sees
        the current runtime parameter list rather than expanded .gate/.up keys.
        """
        idx_name_map = getattr(self, "_dcp_idx_name_map", None)
        if not idx_name_map or not any(isinstance(v, list) for v in idx_name_map.values()):
            return state_dict

        optimizer_key = 'optimizer' if 'optimizer' in state_dict else 'optimizer_state_dict'
        if optimizer_key not in state_dict:
            return state_dict

        loaded_opt_sd = state_dict[optimizer_key]
        native_opt_sd = self.optimizer.state_dict()
        if 'common_step' in loaded_opt_sd.get('state', {}):
            native_opt_sd.setdefault('state', {})['common_step'] = loaded_opt_sd['state']['common_step']
        for idx, mapped in idx_name_map.items():
            if not isinstance(mapped, list) or not mapped:
                continue
            split_slot = loaded_opt_sd['state'][mapped[0]]
            native_slot = native_opt_sd['state'][idx]
            # Tensor values are already in native storage via split views.
            # Non-tensor fields such as step still need to be copied.
            for key, value in split_slot.items():
                if not torch.is_tensor(value):
                    native_slot[key] = value

        collapsed_groups = []
        for loaded_group, native_group in zip(loaded_opt_sd['param_groups'], native_opt_sd['param_groups']):
            group = copy.deepcopy(loaded_group)
            group['params'] = native_group['params']
            collapsed_groups.append(group)
        native_opt_sd['param_groups'] = collapsed_groups
        state_dict[optimizer_key] = native_opt_sd
        return state_dict

    def dtensor_state_dict(
            self,
            module_dtensor_state_dict: dict,
    ) -> dict:
        """Build DTensor state dict for this optimizer from model DTensor state dict.

        Matches this optimizer's parameters to DTensors via ``param_id``, then
        converts optimizer state tensors (exp_avg, exp_avg_sq, etc.) into DTensor
        instances matching the mesh/placements of the corresponding parameters.

        Subclasses override to add class-specific extra state (e.g.,
        ``grad_scaler``, ``fp32_from_fp16_params``) or to change the conversion
        strategy (e.g., distributed optimizer with ChunkInfo).

        Args:
            module_dtensor_state_dict: Flattened dict of parameter name → parameter
                DTensor (output of ``model.dtensor_state_dict()``).

        Returns:
            dict with 'optimizer' key containing the converted state/param_groups.
        """
        self._pre_dtensor_state_dict()

        ordered_params = self._ordered_unique_params()
        split_map = build_split_map(module_dtensor_state_dict)
        model_tensors = get_param_dtensors_with_id(module_dtensor_state_dict)
        sd = self.state_dict()
        opt_sd = sd['optimizer'] if 'optimizer' in sd else sd

        state_len = len(opt_sd['state']) - 1 if 'common_step' in opt_sd['state'] \
            else len(opt_sd['state'])
        if state_len != len(ordered_params):
            raise ValueError(
                f"The number of optimizer states is {len(opt_sd['state'])}, "
                f"the number of parameters that need to be trained is "
                f"{len(ordered_params)}. They must be consistent."
            )

        idx_name_map: dict[int, Union[str, list[str]]] = {}
        split_info_by_key: dict[str, SplitTensorInfo] = {}
        dtensor_opt_sd: dict = {
            'state': {},
            'param_groups': copy.deepcopy(opt_sd['param_groups']),
        }

        for idx, param in enumerate(ordered_params):
            if idx not in opt_sd['state']:
                raise ValueError(
                    f"The parameter {getattr(param, 'model_name', param)} "
                    f"does not have the corresponding optimizer state."
                )
            if self._supports_split_optimizer_state() and id(param) in split_map:
                idx_name_map[idx] = []
                for split_entry in split_map[id(param)]:
                    skey = split_entry.fqn
                    dtensor_opt_sd['state'][skey] = self._build_split_slot(
                        opt_sd['state'][idx], split_entry,
                    )
                    idx_name_map[idx].append(skey)
                    split_info_by_key[skey] = split_entry
                continue

            if id(param) not in model_tensors:
                raise ValueError(
                    f"The parameter {getattr(param, 'model_name', param)} "
                    f"does not have the corresponding dtensor parameter."
                )
            fqn, ref_dt = model_tensors[id(param)]
            self._check_param(param, ref_dt)

            skey = self._state_key(fqn, ref_dt, param)
            dtensor_opt_sd['state'][skey] = self._build_slot(idx, param, ref_dt, opt_sd)
            idx_name_map[idx] = skey

        if 'common_step' in opt_sd['state']:
            dtensor_opt_sd['state']['common_step'] = opt_sd['state']['common_step']

        for pg in dtensor_opt_sd['param_groups']:
            params = []
            for idx in pg['params']:
                mapped = idx_name_map[idx]
                if isinstance(mapped, list):
                    # One fused runtime param becomes multiple DCP optimizer
                    # state keys while loading/saving split checkpoints.
                    params.extend(mapped)
                else:
                    params.append(mapped)
            pg['params'] = params

        self._dcp_idx_name_map = idx_name_map
        self._dcp_split_info_by_key = split_info_by_key
        return {'optimizer': dtensor_opt_sd}

    # Promote state so it can be retrieved or set via
    # "optimizer_instance.state"
    def _get_state(self) -> dict:
        if self.is_stub_optimizer:
            return {}
        return self.optimizer.state

    def _set_state(self, value):
        self.optimizer.state = value

    state = property(_get_state, _set_state)

    # Promote param_groups so it can be retrieved or set via
    # "optimizer_instance.param_groups"
    # (for example, to adjust the learning rate)
    def _get_param_groups(self):
        if self.is_stub_optimizer:
            return []
        else:
            return self.optimizer.param_groups

    def _set_param_groups(self, value):
        self.optimizer.param_groups = value

    param_groups = property(_get_param_groups, _set_param_groups)

    @abstractmethod
    def step(self):
        """Step the optimizer."""
        pass

    @staticmethod
    def _restore_common_per_param_step(state_dict: Dict, step: Union[int, torch.Tensor]):
        for _, param_state in state_dict['state'].items():
            param_state['step'] = copy.deepcopy(step)

    @staticmethod
    def _filter_and_reorder_param_groups(
            current_groups: List[Dict], state_dict_groups: List[Dict]
    ) -> List[Dict]:
        """Filter and reorder state_dict parameter groups to match current optimizer groups.
        Keys used for matching align with those from _get_param_groups:
        (wd_mult, lr_mult, is_expert_parallel, is_decoupled_lr)

        Args:
            current_groups (List[Dict]): Parameter groups from the current optimizer instance.
            state_dict_groups (List[Dict]): Parameter groups loaded from a state dict.

        Returns:
            List[Dict]: Filtered and reordered parameter groups matching the current optimizer.

        Raises:
            ValueError: If parameter groups in state dict don't match current optimizer.
        """
        # Define groups order that is needed in the current optimizer (coming from runtime)
        needed_groups = [
            # NeMo may have different key for required fields, e.g., "wd_mult" to "pre_wd_mult"
            tuple(g[key] if key in g else g[f"pre_{key}"] for key in param_group_identifier_keys)
            + ((g["use_muon"],) if g.get("use_muon") else ())
            for g in current_groups
        ]

        # Keep state_dict param group order since groups are LocalNonpersistentObject
        # and their order is determined at runtime, not from the checkpoint.
        params_in_state_dict_order = [g['params'] for g in state_dict_groups]
        loaded_groups_map = {
            tuple(
                # NeMo may have different key for required fields, e.g., "wd_mult" to "pre_wd_mult"
                group[key] if key in group else group[f"pre_{key}"]
                for key in param_group_identifier_keys
            ) + ((group["use_muon"],) if group.get("use_muon") else ()): group
            for group in state_dict_groups
        }

        final_groups = []
        for key, params in zip(needed_groups, params_in_state_dict_order):
            if key not in loaded_groups_map:
                available_keys = '\n'.join(str(k) for k in loaded_groups_map.keys())
                raise ValueError(
                    f"Could not find parameter group with key {key} in loaded checkpoint.\n"
                    f"Available keys:\n{available_keys}\n"
                    f"Parameter group key definition: {param_group_identifier_keys}"
                )

            # Update group's parameters to preserve state dict ordering
            group = loaded_groups_map[key]
            group['params'] = params
            final_groups.append(group)

        return final_groups


class MixedPrecisionOptimizer(MegatronOptimizer):
    """Base class for both the float-16 and the distributed optimizer.

    Args:
        optimizer (torch.optim.Optimizer): base optimizer such as Adam or SGD.
        config (OptimizerConfig): configuration object for optimizer.
        grad_scaler (MegatronGradScaler): used for scaling gradients. Note that
            this can be None. This case happens when `bf16 = True` and we don't
            use any loss scale. Note that for `bf16 = True`, we can have
            a constant gradient scaler. Also for `bf16 = False`, we
            always require a grad scaler.
        init_state_fn (Callable, optional): function to initialize state in the optimizer.
    """

    def __init__(
            self,
            optimizer: torch.optim.Optimizer,
            config: OptimizerConfig,
            grad_scaler: Optional[MegatronGradScaler],
            init_state_fn: Callable,
    ):
        if has_config_logger_enabled(config):
            log_config_to_disk(config, locals(), prefix=type(self).__name__)

        super().__init__(optimizer, config, init_state_fn)
        self.grad_scaler = grad_scaler

        # None grad scaler is only supported for bf16.
        if self.grad_scaler is None:
            if self.config.fp16:
                raise ValueError('fp16 expects a grad scaler.')

        # Tensor used to determine if a nan/if has happend.
        # Any non-zero value indicates inf/nan.
        # Note that we keep this for the cases that grad scaler is none.
        # We still record nan/inf if we have a bfloat16 with a grad scaler.
        if self.grad_scaler:
            self.found_inf = torch.tensor([0.0], dtype=torch.float, device='cuda')

        # Dummy tensor needed for multi-apply tensor.
        # For bfloat, we don't have multi-tensor apply and for now
        # we set it to none so the multi-tensor apply gets ignored.
        if self.config.bf16:
            self._dummy_overflow_buf = None
        else:
            self._dummy_overflow_buf = torch.tensor([0], dtype=torch.int, device='cuda')

        # In case grad scaler is not passed, define the unity scale.
        if self.grad_scaler is None:
            self._scale_one = torch.tensor([1.0], dtype=torch.float, device='cuda')

    def get_loss_scale(self):
        if self.grad_scaler is None:
            return self._scale_one
        return self.grad_scaler.scale

    def reload_model_params(self, state_dict=None):
        if self.param_groups:
            self._copy_model_params_to_main_params(state_dict=state_dict)

    def _unscale_main_grads_and_check_for_nan(self):

        # Collect main grads.
        if not self.is_stub_optimizer:
            main_grads = self._collect_main_grad_data_for_unscaling()

        # Reset found inf.
        self.found_inf.fill_(0.0)

        if not self.is_stub_optimizer:
            # Unscale and set found inf/nan
            torch._amp_foreach_non_finite_check_and_unscale_(
                main_grads, self.found_inf, self.grad_scaler.inv_scale
            )

        # Update across all model parallel instances.
        torch.distributed.all_reduce(
            self.found_inf,
            op=torch.distributed.ReduceOp.MAX,
            group=self.get_grad_stats_parallel_group(),
        )

        # Check for nan.
        found_inf_flag = self.found_inf.item() > 0

        return found_inf_flag

    @torch.no_grad()
    def prepare_grads(self) -> bool:
        """Pre-processing gradients before the optimizer step, returns whether inf/nan is found."""
        timers = self.config.timers

        # Copy gradients from model params to main params.
        if timers is not None:
            timers('optimizer-copy-to-main-grad', log_level=1).start(
                barrier=self.config.barrier_with_L1_time
            )
        if not self.is_stub_optimizer:
            self._copy_model_grads_to_main_grads()
        if timers is not None:
            timers('optimizer-copy-to-main-grad').stop()

        # Do unscale, check for inf, and update grad scaler only for
        # the case that grad scaler is provided.
        if self.grad_scaler:

            # Unscale and check for inf/nan.
            if timers is not None:
                timers('optimizer-unscale-and-check-inf', log_level=1).start(
                    barrier=self.config.barrier_with_L1_time
                )
            found_inf_flag = self._unscale_main_grads_and_check_for_nan()
            if timers is not None:
                timers('optimizer-unscale-and-check-inf').stop()

            # We are done with scaling gradients
            # so we can update the loss scale.
            self.grad_scaler.update(found_inf_flag)

            return found_inf_flag

        return False

    @torch.no_grad()
    def step_with_ready_grads(self) -> bool:
        """Step the optimizer with ready gradients, return successful."""
        timers = self.config.timers
        # Step the optimizer.
        if timers is not None:
            timers('optimizer-inner-step', log_level=1).start(
                barrier=self.config.barrier_with_L1_time
            )
        if not self.is_stub_optimizer:
            self.optimizer.step()
        if timers is not None:
            timers('optimizer-inner-step').stop()

        # Update params from main params.
        if timers is not None:
            timers('optimizer-copy-main-to-model-params', log_level=1).start(
                barrier=self.config.barrier_with_L1_time
            )
        if not self.is_stub_optimizer:
            if self.config.reuse_grad_buf_for_mxfp8_param_ag:
                # In the case of overlap_param_gather,
                # copy is manually called in the training loop
                if not self.config.overlap_param_gather:                    
                    self.copy_main_params_to_param_buffer()
            else:
                self._copy_main_params_to_model_params()

        if timers is not None:
            timers('optimizer-copy-main-to-model-params').stop()

        return True

    @torch.no_grad()
    def step(self):
        timers = self.config.timers

        found_inf_flag = self.prepare_grads()
        if found_inf_flag:
            return False, None, None

        # Clip the main gradients.
        if timers is not None:
            timers('optimizer-clip-main-grad', log_level=1).start(
                barrier=self.config.barrier_with_L1_time
            )
        grad_norm = 0.0
        if self.config.clip_grad > 0.0:
            grad_norm = self.clip_grad_norm(self.config.clip_grad)
        if timers is not None:
            timers('optimizer-clip-main-grad').stop()

        # Count the zeros in the grads.
        if timers is not None:
            timers('optimizer-count-zeros', log_level=1).start(
                barrier=self.config.barrier_with_L1_time
            )
        num_zeros_in_grad = self.count_zeros() if self.config.log_num_zeros_in_grad else 0
        if timers is not None:
            timers('optimizer-count-zeros').stop()

        # add in pangu
        success = False
        if not (math.isnan(grad_norm) or math.isinf(grad_norm)) and not anomaly_monitor.anomaly_detected:
            success = self.step_with_ready_grads()

        # Successful update.
        return success, grad_norm, num_zeros_in_grad

    def _pre_dtensor_state_dict(self) -> None:
        """Sync Muon state across FSDP ranks before reading state_dict."""
        if hasattr(self.optimizer, 'sync_state_for_checkpoint'):
            self.optimizer.sync_state_for_checkpoint()

    def dtensor_state_dict(
            self,
            module_dtensor_state_dict: dict,
    ) -> dict:
        """Build DTensor state dict, adding ``grad_scaler`` if present."""
        result = super().dtensor_state_dict(module_dtensor_state_dict)
        if self.grad_scaler:
            result['grad_scaler'] = copy.deepcopy(self.grad_scaler.state_dict())
        return result


class Float16OptimizerWithFloat16Params(MixedPrecisionOptimizer):
    """Float16 optimizer for fp16 and bf16 data types.

    Args:
        optimizer (torch.optim.Optimizer): base optimizer such as Adam or SGD.
        config (OptimizerConfig): configuration object for optimizer.
        grad_scaler (MegatronGradScaler): used for scaling gradients. Note that
            this can be None. This case happens when `bf16 = True` and we don't
            use any loss scale. Note that for `bf16 = True`, we can have
            a constant gradient scaler. Also for `bf16 = False`, we
            always require a grad scaler.
        init_state_fn (Callable, optional): function to initialize state in the optimizer.
    """

    def __init__(
            self,
            optimizer: torch.optim.Optimizer,
            config: OptimizerConfig,
            grad_scaler: MegatronGradScaler,
            init_state_fn: Callable,
    ):

        super().__init__(optimizer, config, grad_scaler, init_state_fn)

        # Handle main parameters.

        if optimizer:
            accuracy_dump_enabled = getattr(get_args(), 'register_accuracy_hook', False)
            # Three groups of parameters:
            #   float16_groups: original float16 parameters
            #   fp32_from_float16_groups: fp32 copy of float16 parameters
            #   fp32_from_fp32_groups: original fp32 parameters
            self.float16_groups = []
            self.fp32_from_float16_groups = []
            self.fp32_from_fp32_groups = []

            # For all the groups in the original optimizer:
            for param_group in self.optimizer.param_groups:
                float16_params_this_group = []
                fp32_params_this_group = []
                fp32_from_float16_params_this_group = []
                # For all the parameters in this group:
                for i, param in enumerate(param_group['params']):
                    if param.requires_grad:

                        # float16 params:
                        if param.type() in ['torch.cuda.HalfTensor', 'torch.cuda.BFloat16Tensor']:
                            float16_params_this_group.append(param)
                            # Create a copy

                            if isinstance(param, DTensor):
                                if isinstance(param._local_tensor, MXFP8Tensor):
                                    if hasattr(param, '_high_precision_init_val'):
                                        dim, start, end = get_shard_range(param)
                                        # construct a new dtensor with same distribution
                                        slices = [slice(None)] * param._high_precision_init_val.dim()
                                        slices[dim] = slice(start, end)
                                        main_param = DTensor.from_local(
                                            local_tensor=param._high_precision_init_val[tuple(slices)]
                                            .detach()
                                            .clone()
                                            .float()
                                            .to(param.device),
                                            device_mesh=param.device_mesh,
                                            placements=param.placements,
                                        )

                                        param._high_precision_init_val = None
                                        delattr(param, '_high_precision_init_val')

                                        if main_param._local_tensor.shape != param._local_tensor.shape:
                                            raise ValueError(
                                                f"main_param shape {main_param._local_tensor.shape} doesn't match"
                                                f"param shap {param._local_tensor.shape}"
                                            )
                                    else:
                                        raise ValueError(
                                            "Cannot initialize the optimizer for FP8 model weights because "
                                            "the high-precision initial values (`_high_precision_init_val`) "
                                            " were not found. FP8 master weights must be initialized from "
                                            " unquantized BF16/FP32 values."
                                        )
                                else:
                                    main_param = param.detach().clone().float()
                            else:
                                if isinstance(param, MXFP8Tensor):
                                    if hasattr(param, '_high_precision_init_val'):
                                        main_param = param._high_precision_init_val.detach().clone(). \
                                                float().to(param.device)
                                    else:
                                        raise ValueError(
                                            "Cannot initialize the optimizer for FP8 model weights because "
                                            "the high-precision initial values (`_high_precision_init_val`) "
                                            "were not found. FP8 master weights must be initialized from "
                                            "unquantized BF16/FP32 values."
                                        )
                                else:
                                    main_param = param.detach().clone().float()

                            # Copy tensor model parallel attributes.
                            copy_tensor_model_parallel_attributes(main_param, param)
                            if hasattr(param, 'shared'):
                                main_param.shared = param.shared
                            if hasattr(param, 'muon_shape'):
                                main_param.muon_shape = param.muon_shape
                            if hasattr(param, 'model_name'):
                                main_param.model_name = param.model_name
                            if accuracy_dump_enabled and hasattr(param, 'model_chunk_id'):
                                main_param.model_chunk_id = param.model_chunk_id
                            if hasattr(param, 'ns_shape'):
                                main_param.ns_shape = param.ns_shape
                            if hasattr(param, 'not_allgather'):
                                main_param.not_allgather = param.not_allgather
                            # Replace the optimizer params with the new fp32 copy.
                            param_group['params'][i] = main_param

                            # Store handle to main_param.
                            param.main_param = main_param

                            fp32_from_float16_params_this_group.append(main_param)
                            # Reset existing state dict key to the new main param.
                            if param in self.optimizer.state:
                                self.optimizer.state[main_param] = self.optimizer.state.pop(param)
                        # fp32 params.
                        elif param.type() == 'torch.cuda.FloatTensor':
                            fp32_params_this_group.append(param)
                            param_group['params'][i] = param

                        else:
                            raise TypeError(
                                'Wrapped parameters must be one of '
                                'torch.cuda.FloatTensor,  '
                                'torch.cuda.HalfTensor, or '
                                'torch.cuda.BFloat16Tensor. '
                                'Received {}'.format(param.type())
                            )

                self.float16_groups.append(float16_params_this_group)
                self.fp32_from_float16_groups.append(fp32_from_float16_params_this_group)
                self.fp32_from_fp32_groups.append(fp32_params_this_group)
            self.is_stub_optimizer = False
        else:
            self.is_stub_optimizer = True

    def zero_grad(self, set_to_none=True):
        """We only need to zero the model related parameters, i.e.,
        float16_groups & fp32_from_fp32_groups. We additionally zero
        fp32_from_float16_groups as a memory optimization to reduce
        fragmentation; in the case of set_to_none==True, the space
        used by this field can be safely deallocated at this point.
        """
        if self.is_stub_optimizer:
            return
        for group in self.float16_groups:
            _zero_grad_group_helper(group, set_to_none)
        for group in self.fp32_from_float16_groups:
            _zero_grad_group_helper(group, set_to_none)
        for group in self.fp32_from_fp32_groups:
            _zero_grad_group_helper(group, set_to_none)

    def _collect_main_grad_data_for_unscaling(self):
        if self.is_stub_optimizer:
            return None

        main_grads = []

        # fp32 params from float16 ones.
        for main_group in self.fp32_from_float16_groups:
            for main_param in main_group:
                if main_param.grad is not None:
                    main_grads.append(main_param.grad.data)

        # Append fp32 parameters.
        for main_group in self.fp32_from_fp32_groups:
            for main_param in main_group:
                if main_param.grad is not None:
                    main_grads.append(main_param.grad.data)

        return main_grads

    def _get_model_and_main_params_data_float16(self):
        model_data = []
        main_data = []
        for model_group, main_group in zip(self.float16_groups, self.fp32_from_float16_groups):
            for model_param, main_param in zip(model_group, main_group):
                model_data.append(model_param.data)
                main_data.append(main_param.data)

                # For FSDP2 + MXFP8: save the high-precision (FP32) value before
                # copy_ triggers quantization, so checkpoint saving can use BF16
                # weights instead of MXFP8 quantized data.
                data = model_param.data
                if isinstance(data, DTensor) and isinstance(data._local_tensor, MXFP8Tensor):
                    model_param.high_precision_val = main_param.data
                elif isinstance(data, MXFP8Tensor):
                    model_param.high_precision_val = main_param.data

        return model_data, main_data

    def _copy_model_grads_to_main_grads(self):
        # This only needs to be done for the float16 group.
        for model_group, main_group in zip(self.float16_groups, self.fp32_from_float16_groups):
            for model_param, main_param in zip(model_group, main_group):
                if hasattr(model_param, 'main_grad') and model_param.main_grad is not None:
                    main_param.grad = model_param.main_grad.float()
                else:
                    if model_param.grad is not None:
                        main_param.grad = model_param.grad.float()

                # Safe to deallocate model's grad/main_grad after copying.
                # (If using contiguous buffers, main_grad's memory should
                # persist and therefore should not be deallocated.)
                model_param.grad = None

        # For fp32 grads, we need to reset the grads to main grad.
        for model_group in self.fp32_from_fp32_groups:
            for model_param in model_group:
                model_param.grad = model_param.main_grad

    def _copy_main_params_to_model_params(self):
        # Only needed for the float16 params.
        model_data, main_data = self._get_model_and_main_params_data_float16()
        _multi_tensor_copy_this_to_that(
            this=main_data, that=model_data, overflow_buf=self._dummy_overflow_buf
        )

    def _build_main_param_to_sd_param_map(self, state_dict):
        """Create a map from FP32 main params to tensors in state_dict.

        Uses main_param.model_name as the matching key (mirrors
        DistributedOptimizer._build_model_param_to_state_dict_param_map)
        because optimizer construction replaces param_group entries with
        main_param, making the original model_param references unavailable.
        """
        if "model" in state_dict and isinstance(state_dict["model"], dict):
            sd_flat = state_dict["model"]
        else:
            sd_flat = state_dict
        sd_keys = set(sd_flat.keys())
        main_param_to_state_dict_param_map = {}
        for main_group in self.fp32_from_float16_groups:
            for main_param in main_group:
                param_name = getattr(main_param, "model_name", None)
                if param_name is None:
                    raise ValueError(
                        "main_param missing 'model_name' attribute, "
                        "cannot match to state_dict"
                    )
                while param_name.startswith("module."):
                    param_name = param_name[len("module."):]
                matched_keys = [k for k in sd_keys if param_name in k]
                if len(matched_keys) != 1:
                    raise ValueError(
                        f"Parameter {param_name} has {len(matched_keys)} matches "
                        f"in state dict (need exactly 1)"
                    )
                sd_param = sd_flat[matched_keys[0]]
                if main_param.shape != sd_param.shape:
                    raise ValueError(
                        f"main_param.shape {main_param.shape} != "
                        f"state_dict_param.shape {sd_param.shape}"
                    )
                main_param_to_state_dict_param_map[main_param] = sd_param
                sd_keys.remove(matched_keys[0])
        return main_param_to_state_dict_param_map

    def _copy_sd_param_to_main_param(self, sd_param, main_param):
        """Copy a single state_dict param to FP32 main param.

        Raises TypeError if sd_param is a quantized tensor (MXFP8/QuantizedTensor),
        because the save_bf16_model checkpoint path should only contain BF16/FP32
        weights. A quantized tensor here indicates a bug in the save path.
        """
        param_name = getattr(main_param, "model_name", "unknown")
        if isinstance(main_param, DTensor):
            # main_param is sharded; write to its local shard only
            if isinstance(sd_param, DTensor):
                src_local = sd_param.to_local()
                if isinstance(src_local, MXFP8Tensor):
                    raise TypeError(
                        f"Cannot load quantized tensor into FP32 main param "
                        f"'{param_name}': src_local is MXFP8Tensor, "
                        f"shape={tuple(src_local.shape)}"
                    )
                main_param._local_tensor.copy_(src_local.float())
            elif isinstance(sd_param, (MXFP8Tensor, QuantizedTensor)):
                raise TypeError(
                    f"Cannot load quantized tensor into FP32 main param "
                    f"'{param_name}': sd_param is {type(sd_param).__name__}, "
                    f"shape={tuple(sd_param.shape)}"
                )
            else:
                main_param._local_tensor.copy_(sd_param.float())
        else:
            if isinstance(sd_param, DTensor):
                main_param.data.copy_(sd_param.to_local().float())
            elif isinstance(sd_param, (MXFP8Tensor, QuantizedTensor)):
                raise TypeError(
                    f"Cannot load quantized tensor into FP32 main param "
                    f"'{param_name}': sd_param is {type(sd_param).__name__}, "
                    f"shape={tuple(sd_param.shape)}"
                )
            else:
                main_param.data.copy_(sd_param.float())

    def _copy_model_params_to_main_params(self, state_dict=None):
        # Only needed for the float16 params.
        if state_dict is None:
            model_data, main_data = self._get_model_and_main_params_data_float16()
            _multi_tensor_copy_this_to_that(
                this=model_data, that=main_data, overflow_buf=self._dummy_overflow_buf
            )
            return

        # Build a mapping from the model params to the corresponding tensors in the state dict,
        # so that whenever the model params are used to initialize the main params, they can be
        # replaced by the corresponding tensors from the state dict to initialize the master
        # weights.
        main_param_to_sd_param_map = self._build_main_param_to_sd_param_map(
            state_dict
        )

        for main_group in self.fp32_from_float16_groups:
            for main_param in main_group:
                # Use param from state_dict to initialize main_param
                sd_param = main_param_to_sd_param_map[main_param]
                self._copy_sd_param_to_main_param(sd_param, main_param)

    def _iter_fp32_from_float16_params(self):
        """Yield FP32 main parameters converted from FP16 model parameters."""
        for param_group in self.fp32_from_float16_groups:
            yield from param_group

    def _iter_all_main_params(self):
        for param_group in self.fp32_from_float16_groups:
            yield from param_group
        for param_group in self.fp32_from_fp32_groups:
            yield from param_group

    def _uses_owner_state_interface(self):
        return callable(getattr(self.optimizer, "iter_recovery_state_tensors", None))

    def _recovery_main_params(self):
        if self._uses_owner_state_interface():
            yield from self._iter_all_main_params()
        else:
            yield from self._iter_fp32_from_float16_params()

    def _iter_param_and_state_tensors(self):
        """Yield main parameters and momentum tensors stored in optimizer state.

        Used by step fast recovery to mark optimizer tensors safe during clean
        and to transfer optimizer state tensors during peer repair. The FP32
        main parameters converted from FP16 parameters are handled separately
        (via ``_recovery_main_params``).
        """
        if self._uses_owner_state_interface():
            yield from self.optimizer.iter_recovery_state_tensors()
            return

        for main_param, optim_state in self.optimizer.state.items():
            yield main_param
            yield _get_required_optimizer_state(optim_state, 'exp_avg')
            yield _get_required_optimizer_state(optim_state, 'exp_avg_sq')

    def update_npu_tensor_to_safe(self):
        """Called in step quick recovery clean callback, update optimizer tensors to safe state.
        """
        from torch_npu.npu._recovery import update_npu_tensor_to_safe
        from PanGu.hyper_parallel import SkipDTensorDispatch

        with SkipDTensorDispatch():
            if self._uses_owner_state_interface():
                # 覆盖全部 main parameter（fp32_from_float16 + fp32_from_fp32），
                # 随后 _iter_param_and_state_tensors 只补 optimizer state。
                for main_param in self._recovery_main_params():
                    update_npu_tensor_to_safe(main_param)
            for tensor in self._iter_param_and_state_tensors():
                update_npu_tensor_to_safe(tensor)

    def send_param_state(self, dst, group):
        from PanGu.hyper_parallel import SkipDTensorDispatch
        _log_recovery_state_meta(self.optimizer, "send")

        with SkipDTensorDispatch():
            for main_param in self._recovery_main_params():
                torch.distributed.send(
                    main_param.detach().view(-1).npu(), dst=dst, group=group)

            for tensor in self._iter_param_and_state_tensors():
                torch.distributed.send(
                    tensor.detach().view(-1).npu(), dst=dst, group=group)

    def recv_and_load_param_state(self, src, group):
        from PanGu.hyper_parallel import SkipDTensorDispatch
        _log_recovery_state_meta(self.optimizer, "recv")
        with SkipDTensorDispatch():
            for main_param in self._recovery_main_params():
                torch.distributed.recv(
                    main_param.view(-1).data, src=src, group=group)

            for tensor in self._iter_param_and_state_tensors():
                torch.distributed.recv(
                    tensor.view(-1).data, src=src, group=group)

    def state_dict(self, is_loading: bool = False):
        if is_loading:
            self.init_state_fn(self.optimizer, self.config)

        state_dict = {}
        state_dict['optimizer'] = self.optimizer.state_dict()
        if self.grad_scaler:
            state_dict['grad_scaler'] = self.grad_scaler.state_dict()
        state_dict['fp32_from_fp16_params'] = self.fp32_from_float16_groups
        return state_dict

    def load_state_dict(self, state_dict):
        # Optimizer.
        optimizer_key = 'optimizer'
        if optimizer_key not in state_dict:
            optimizer_key = 'optimizer_state_dict'
            logger.info('***WARNING*** loading optimizer from an old checkpoint ...')
        if 'common_step' in state_dict[optimizer_key]['state']:
            common_step = state_dict[optimizer_key]['state'].pop('common_step')
            self._restore_common_per_param_step(state_dict[optimizer_key], common_step)

        # Filter and reorder param groups to match current optimizer
        state_dict[optimizer_key]['param_groups'] = self._filter_and_reorder_param_groups(
            self.optimizer.param_groups, state_dict[optimizer_key]['param_groups']
        )
        self.optimizer.load_state_dict(state_dict[optimizer_key])

        # Grad scaler.
        if 'grad_scaler' not in state_dict:
            if self.config.fp16:
                logger.info('***WARNING*** found an old checkpoint, will not load grad scaler ...')
        else:
            if self.grad_scaler:
                self.grad_scaler.load_state_dict(state_dict['grad_scaler'])
            else:
                logger.info(
                    '***WARNING*** fould the grad scaler in the '
                    'checkpoint but it is None in the class. '
                    'Skipping loading grad scaler ...'
                )

        # Copy data for the main params.
        fp32_from_float16_params_key = 'fp32_from_fp16_params'
        if fp32_from_float16_params_key not in state_dict:
            fp32_from_float16_params_key = 'fp32_from_fp16'
        for current_group, saved_group in zip(
                self.fp32_from_float16_groups, state_dict[fp32_from_float16_params_key]
        ):
            for current_param, saved_param in zip(current_group, saved_group):
                current_param.data.copy_(saved_param.data)

    def dtensor_state_dict(
            self,
            module_dtensor_state_dict: dict,
    ) -> dict:
        """Build DTensor state dict, adding ``fp32_from_fp16_params``."""
        result = super().dtensor_state_dict(module_dtensor_state_dict)
        id_dtensor_dict = get_param_dtensors_with_id(module_dtensor_state_dict)
        split_map = build_split_map(module_dtensor_state_dict)

        # Split params expand one runtime fp32 master param into multiple DCP
        # tensors.  Use FQN keys so load does not depend on list ordering.
        use_named_fp32_state = any(
            self._supports_split_optimizer_state() and id(p) in split_map
            for group_params in self.fp32_from_float16_groups
            for p in group_params
        )
        dtensor_fp32_float16_params_sd = {} if use_named_fp32_state else []
        for group_params in self.fp32_from_float16_groups:
            group_converted = []
            for p in group_params:
                if self._supports_split_optimizer_state() and id(p) in split_map:
                    for split_entry in split_map[id(p)]:
                        parent_view_shape = split_entry.parent_view_shape
                        # fp32 master params use split views as DCP targets, so
                        # load writes directly into the current master storage.
                        base = local_shard_tensor(p).view(parent_view_shape) if parent_view_shape is not None \
                            else local_shard_tensor(p)
                        view = base[split_entry.local_slices]
                        setattr(view, CHUNK_INFO, split_entry.chunk_info)
                        dtensor_fp32_float16_params_sd[split_entry.fqn] = view
                    continue
                _key, ref_dt = id_dtensor_dict[id(p)]
                if not isinstance(p, DTensor):
                    raise ValueError(
                        f"The param should be DTensor, but got param {_key!r} "
                        f"is {type(p).__name__}."
                    )
                converted = DTensor.from_local(
                    local_shard_tensor(p), ref_dt.device_mesh, ref_dt.placements,
                )
                if use_named_fp32_state:
                    dtensor_fp32_float16_params_sd[_key] = converted
                else:
                    group_converted.append(converted)
            if not use_named_fp32_state:
                dtensor_fp32_float16_params_sd.append(group_converted)
        result['fp32_from_fp16_params'] = dtensor_fp32_float16_params_sd
        return result

    def _has_split_dcp_state(self) -> bool:
        idx_name_map = getattr(self, "_dcp_idx_name_map", None)
        return bool(idx_name_map) and any(isinstance(v, list) for v in idx_name_map.values())

    def _require_named_fp32_params(self, state_dict: dict) -> dict:
        loaded_fp32_params = state_dict['fp32_from_fp16_params']
        if isinstance(loaded_fp32_params, dict):
            return loaded_fp32_params
        raise ValueError(
            "Split DCP optimizer checkpoints require 'fp32_from_fp16_params' "
            "to be keyed by parameter FQN. Old split-list optimizer checkpoints "
            "are not supported."
        )

    def postprocess_dcp_loaded_state_dict(self, state_dict: dict) -> dict:
        state_dict = super().postprocess_dcp_loaded_state_dict(state_dict)
        if self._has_split_dcp_state():
            self._require_named_fp32_params(state_dict)
            # Restore the native nested group structure expected by load_state_dict().
            state_dict['fp32_from_fp16_params'] = self.fp32_from_float16_groups
        return state_dict


class FP32Optimizer(MegatronOptimizer):
    """Float32 optimizer.

    Args:
        optimizer (torch.optim.Optimizer): base optimizer such as Adam or SGD.
        config (OptimizerConfig): configuration object for optimizer.
        init_state_fn (Callable, optional): function to initialize state in the optimizer.
    """

    def __init__(
            self, optimizer: torch.optim.Optimizer, config: OptimizerConfig, init_state_fn: Callable
    ):
        if has_config_logger_enabled(config):
            log_config_to_disk(config, locals(), prefix=type(self).__name__)

        super(FP32Optimizer, self).__init__(optimizer, config, init_state_fn)

        self._scale = torch.tensor([1.0], dtype=torch.float, device='cuda')
        self.is_stub_optimizer = True if optimizer is None else False

    def zero_grad(self, set_to_none=True):
        """Copied from torch.optim.optimizer"""
        if self.is_stub_optimizer:
            return
        for group in self.optimizer.param_groups:
            _zero_grad_group_helper(group['params'], set_to_none)

    def get_loss_scale(self):
        """FP32 optimizer does not do any scaling."""
        return self._scale

    @torch.no_grad()
    def prepare_grads(self) -> bool:
        """Pre-processing gradients before the optimizer step, returns whether inf/nan is found."""
        if self.is_stub_optimizer:
            return False
        timers = self.config.timers

        # Copy main_grads to grads.
        if timers is not None:
            timers('optimizer-copy-to-main-grad', log_level=1).start(
                barrier=self.config.barrier_with_L1_time
            )
        for param_group in self.optimizer.param_groups:
            for param in param_group['params']:
                if hasattr(param, 'main_grad'):
                    param.grad = param.main_grad
        if timers is not None:
            timers('optimizer-copy-to-main-grad').stop()

        return False

    @torch.no_grad()
    def step_with_ready_grads(self) -> bool:
        """Step the optimizer with ready gradients, return successful."""
        if self.is_stub_optimizer:
            return True
        timers = self.config.timers

        # Update parameters.
        if timers is not None:
            timers('optimizer-inner-step', log_level=1).start(
                barrier=self.config.barrier_with_L1_time
            )
        self.optimizer.step()
        if timers is not None:
            timers('optimizer-inner-step').stop()

        return True

    @torch.no_grad()
    def step(self):
        """Clip gradients (if needed) and step the base optimizer.
        Always return successful since there is no overflow.
        """
        timers = self.config.timers

        found_inf_flag = self.prepare_grads()
        if found_inf_flag:
            return False, None, None

        # Clip gradients.
        if timers is not None:
            timers('optimizer-clip-main-grad', log_level=1).start(
                barrier=self.config.barrier_with_L1_time
            )
        grad_norm = None
        if self.config.clip_grad > 0.0:
            grad_norm = self.clip_grad_norm(self.config.clip_grad)
        if timers is not None:
            timers('optimizer-clip-main-grad').stop()

        # Count the zeros in the grads.
        if timers is not None:
            timers('optimizer-count-zeros', log_level=1).start(
                barrier=self.config.barrier_with_L1_time
            )
        num_zeros_in_grad = self.count_zeros() if self.config.log_num_zeros_in_grad else None
        if timers is not None:
            timers('optimizer-count-zeros').stop()

        success = False
        if not (math.isnan(grad_norm) or math.isinf(grad_norm)) and not anomaly_monitor.anomaly_detected:
            success = self.step_with_ready_grads()

        # No overflow for FP32 optimizer.
        return success, grad_norm, num_zeros_in_grad

    def reload_model_params(self, state_dict=None):
        pass

    def state_dict(self):
        return self.optimizer.state_dict()

    def load_state_dict(self, state_dict):
        if 'common_step' in state_dict['state']:
            common_step = state_dict['state'].pop('common_step')
            self._restore_common_per_param_step(state_dict, common_step)

        # Filter and reorder param groups to match current optimizer
        state_dict['param_groups'] = self._filter_and_reorder_param_groups(
            self.optimizer.param_groups, state_dict['param_groups']
        )
        self.optimizer.load_state_dict(state_dict)


class ProxyDict:
    """
    A dictionary-like object that proxies to a list of dictionaries.

    e.g., ProxyDict([{'a': 1}, {'b': 2}]) behaves like:
    {
        (0, 'a'): 1,
        (1, 'b'): 2,
    }
    We use tuples as keys to avoid ambiguity with the keys of the inner dicts.
    """

    def __init__(self, inner_dicts: List[dict]):
        self._inner_dicts = inner_dicts

    def __getitem__(self, key: Tuple[int, str]):
        idx, inner_key = key
        return self._inner_dicts[idx].get(inner_key)

    def __setitem__(self, key: Tuple[int, str], value: Any):
        idx, inner_key = key
        self._inner_dicts[idx][inner_key] = value

    def __len__(self) -> int:
        return sum([len(inner_dict) for inner_dict in self._inner_dicts])

    def __iter__(self):
        for idx, inner_dict in enumerate(self._inner_dicts):
            for inner_key in inner_dict:
                yield (idx, inner_key)

    def items(self):
        """Return generator over underlying items."""
        for idx, inner_dict in enumerate(self._inner_dicts):
            for inner_key, value in inner_dict.items():
                yield (idx, inner_key), value


class ChainedOptimizer(MegatronOptimizer):
    """ChainedOptimizer is designed for a collection of optimizers.

    These optimizers are responsible for different parts of multiple models for
    a training task and will be executed one-by-one when the model is updated.

    Args:
        chained_optimizers: a list of optimizers.
    """

    def __init__(self, chained_optimizers: List[MegatronOptimizer]):
        # Do not call super().__init__() because the parent sets self.optimizer
        # which conflicts with this class's @property optimizer (no setter).
        # Instead, set the required parent attributes directly.
        self.config = None

        def _noop_init_state(x):
            pass

        self.init_state_fn = _noop_init_state
        self.model_chunks = []
        # chained_optimizers would be empty in the case that a rank
        # has no trainable parameters
        if chained_optimizers:
            self.config = getattr(chained_optimizers[0], 'config', None)
            for optimizer in chained_optimizers:
                if hasattr(optimizer, 'model_chunks'):
                    for model_chunk in optimizer.model_chunks:
                        if model_chunk not in self.model_chunks:
                            self.model_chunks.append(model_chunk)
                optimizer_config = getattr(optimizer, 'config', None)
                if self.config != optimizer_config:
                    raise ValueError(f"self.config != optimizer_config")
            # If all optimizers are stub optimizers, the ChainedOptimizer is also a stub optimizer
            self.is_stub_optimizer = all(
                getattr(optimizer, 'is_stub_optimizer', False) for optimizer in chained_optimizers
            )

        else:
            self.is_stub_optimizer = True
        self.chained_optimizers = chained_optimizers

    @property
    def optimizer(self):
        """
        Access underlying optimizer when only one optimizer included for backward compatibility.
        """
        if len(self.chained_optimizers) != 1:
            raise ValueError("ChainedOptimizer has more than one optimizer when accessing self.optimizer")
        return self.chained_optimizers[0].optimizer

    def _get_param_groups(self) -> List[dict]:
        """Get param_groups aggregated over underlying optimizers."""
        param_groups = []
        for optimizer in self.chained_optimizers:
            param_groups += optimizer.param_groups
        return param_groups

    def _set_param_groups(self, value):
        if not isinstance(value, list):
            raise TypeError("new_param_groups should be a list")
        if len(value) != len(self.param_groups):
            raise ValueError("The size of new_param_groups must be equal to origin param_groups")
        start = 0
        for optimizer in self.chained_optimizers:
            optimizer.param_groups = value[start: start + len(optimizer.param_groups)]
            start += len(optimizer.param_groups)

    param_groups = property(_get_param_groups, _set_param_groups)

    @property
    def state(self) -> ProxyDict:
        """
        Return optimizer state with tuple keys, where the first element is the
        index of the optimizer in the list of chained optimizers.
        """
        return ProxyDict([opt.state for opt in self.chained_optimizers])

    def zero_grad(self, set_to_none=True):
        for optimizer in self.chained_optimizers:
            optimizer.zero_grad(set_to_none)

    def get_loss_scale(self):
        if self.chained_optimizers:
            return self.chained_optimizers[0].get_loss_scale()
        else:
            return torch.tensor([1.0], dtype=torch.float32, device=torch.cuda.current_device())

    def _split_state_dict(self, state_dict):
        """Split the state dict into sub-state dicts according to the chunks of each sub-optimizer
        in this chained optimizer.

        For example, assume there are two sub-optimizers in total: the first has 1 model chunk, and
        the second has 7 model chunks. The state dict contains model0 ~ model7. This function splits
        the state dict into two sub-state dicts: the first contains model0, and the second contains
        model1 ~ model7 (but renamed as model0 ~ model6).
        """
        state_dicts = [None] * len(self.chained_optimizers)
        if state_dict is not None:
            if len(self.model_chunks) <= 1:
                # All sub-optimizers share the same model chunk (or none in
                # FSDP where model_chunks is empty), so each needs the full
                # state_dict to look up its own params.
                for i in range(len(self.chained_optimizers)):
                    state_dicts[i] = state_dict
            else:
                # Split state_dict if needed
                prefix = "model" if "model0" in state_dict.keys() else "model_"
                offset = 0
                for optimizer_idx, optimizer in enumerate(self.chained_optimizers):
                    if hasattr(optimizer, "model_chunks"):
                        d = {}
                        for chunk_idx in range(len(optimizer.model_chunks)):
                            key = f"{prefix}{offset}"
                            if key not in state_dict:
                                raise KeyError(f"Wrong state_dict format, cannot find '{key}' in state_dict. "
                                               f"Available keys: {list(state_dict.keys())[:20]}...")
                            d[f"{prefix}{chunk_idx}"] = state_dict[f"{prefix}{offset}"]
                            offset += 1
                        if len(d) > 0:
                            state_dicts[optimizer_idx] = d
        return state_dicts

    def reload_model_params(self, state_dict=None):
        state_dicts = self._split_state_dict(state_dict)
        for idx, optimizer in enumerate(self.chained_optimizers):
            optimizer.reload_model_params(state_dict=state_dicts[idx])

    def _copy_main_params_to_model_params(self):
        """Copy main parameters to model parameters for all child optimizers."""
        for optimizer in self.chained_optimizers:
            optimizer._copy_main_params_to_model_params()

    # Step quick recovery, chained optimizer cleans sub-optimizer states one by one.
    def update_npu_tensor_to_safe(self):
        for optimizer in self.chained_optimizers:
            if not hasattr(optimizer, 'update_npu_tensor_to_safe'):
                raise RuntimeError("Optimizer type is not supported")
            optimizer.update_npu_tensor_to_safe()

    def state_dict(self):
        if len(self.chained_optimizers) == 1:
            optimizer = self.chained_optimizers[0]
            if optimizer.is_stub_optimizer:
                return None
            return optimizer.state_dict()

        return [
            None if optimizer.is_stub_optimizer else optimizer.state_dict()
            for optimizer in self.chained_optimizers
        ]

    def load_state_dict(self, state_dict):
        # If there is only one optimizer, we read the state dict as a single optimizer.
        if len(self.chained_optimizers) == 1:
            optimizer = self.chained_optimizers[0]
            if not optimizer.is_stub_optimizer:
                optimizer.load_state_dict(state_dict)
            return
        if len(self.chained_optimizers) != len(state_dict):
            raise RuntimeError(
                f'Expected {len(self.chained_optimizers)} entries'
                f' in state dict, but got {len(state_dict)}.'
            )
        if isinstance(state_dict, dict):
            state_dict = (v for k, v in sorted(state_dict.items()))
        for optimizer, state in zip(self.chained_optimizers, state_dict):
            if optimizer.is_stub_optimizer:
                continue
            optimizer.load_state_dict(state)
        self._synchronize_steps()

    def dtensor_state_dict(
            self,
            module_dtensor_state_dict: dict,
    ) -> Optional[dict]:
        """Build DTensor optimizer state dict from model DTensor state dict.

        Delegates to each sub-optimizer's
        :meth:`~MegatronOptimizer.dtensor_state_dict` and combines the results.

        Args:
            module_dtensor_state_dict: Flattened dict of parameter name to
                parameter DTensor (the output of ``model.dtensor_state_dict()``).

        Returns:
            DTensor optimizer state dict with tensors converted to DTensor, or
            ``None`` for a single stub optimizer.
        """
        ret_sd: Dict[str, Optional[dict]] = {}
        for i, optimizer in enumerate(self.chained_optimizers):
            if optimizer.is_stub_optimizer:
                ret_sd[str(i)] = None
                continue
            ret_sd[str(i)] = optimizer.dtensor_state_dict(module_dtensor_state_dict)

        return ret_sd[str(0)] if len(ret_sd) == 1 else ret_sd

    def postprocess_dcp_loaded_state_dict(self, state_dict: Optional[dict]) -> Optional[dict]:
        """Dispatch split-state postprocessing to chained sub-optimizers."""
        if len(self.chained_optimizers) == 1:
            optimizer = self.chained_optimizers[0]
            if optimizer.is_stub_optimizer:
                return state_dict
            return optimizer.postprocess_dcp_loaded_state_dict(state_dict)
        for i, optimizer in enumerate(self.chained_optimizers):
            if optimizer.is_stub_optimizer:
                continue
            key = str(i)
            if key in state_dict and hasattr(optimizer, "postprocess_dcp_loaded_state_dict"):
                state_dict[key] = optimizer.postprocess_dcp_loaded_state_dict(state_dict[key])
        return state_dict

    @torch.no_grad()
    def prepare_grads(self) -> bool:
        """Pre-processing gradients before the optimizer step, returns whether inf/nan is found."""
        found_inf_flag = False
        for optimizer in self.chained_optimizers:
            found_inf_flag |= optimizer.prepare_grads()

        return found_inf_flag

    @TFTUpdateManager.tft_update
    @torch.no_grad()
    def step_with_ready_grads(self) -> bool:
        """Step the optimizer with ready gradients, return successful."""
        success = True
        for optimizer_idx, optimizer in enumerate(self.chained_optimizers):
            success &= optimizer.step_with_ready_grads()
            if self.config.overlap_param_gather_with_optimizer_step and optimizer_idx == 0:
                if not success:
                    raise RuntimeError("optimizer.step_with_ready_grads failed!")
                if len(optimizer.model_chunks) != 1:
                    raise ValueError(f"optimizer.model_chunks should be 1, but get {optimizer.model_chunks}.")
                optimizer.model_chunks[0].start_param_sync(force_dispatch=True)

        return success

    def grads_states_parallel_group_is_shared(self):
        """Check if all optimizers share the same gradient statistics parallel group."""
        reference_group = self.chained_optimizers[0].get_grad_stats_parallel_group()
        return all(
            optimizer.get_grad_stats_parallel_group() == reference_group
            for optimizer in self.chained_optimizers
        )

    def get_grad_stats_parallel_group(self) -> torch.distributed.ProcessGroup:
        if not self.grads_states_parallel_group_is_shared():
            raise RuntimeError("Can't use get_grad_stats_parallel_group() for ChainedOptimizer, "
                            "since grads states parallel group are not shared across all optimizers")
        return self.chained_optimizers[0].get_grad_stats_parallel_group()

    @torch.no_grad()
    def get_grad_norm(self):
        if len(self.chained_optimizers) == 1:
            return self.chained_optimizers[0].get_grad_norm()
        if self.grads_states_parallel_group_is_shared():
            grads_for_norm = []
            for optimizer in self.chained_optimizers:
                grads_for_norm += optimizer.get_main_grads_for_grad_norm()
            grad_norm = get_grad_norm_fp32(
                grads_for_norm,
                grad_stats_parallel_group=self.get_grad_stats_parallel_group(),
                grad_norm_fp64=self.config.grad_norm_fp64,
            )
        else:
            grad_norms = []
            for optimizer in self.chained_optimizers:
                _grad_norm = optimizer.get_grad_norm()
                grad_norms += [_grad_norm if _grad_norm else 0.0]
            grad_norm = math.sqrt(sum([x ** 2 for x in grad_norms]))
        return grad_norm

    @torch.no_grad()
    def count_zeros(self):
        num_zeros_in_grad = 0
        for optimizer in self.chained_optimizers:
            num_zeros_in_grad += (
                optimizer.count_zeros() if optimizer.config.log_num_zeros_in_grad else 0
            )
        return num_zeros_in_grad

    @torch.no_grad()
    def step(self):
        """ChainedOptimizer will step all optimizers one by one."""
        found_inf_flag = self.prepare_grads()
        if found_inf_flag:
            return False, None, None

        grad_norm = self.get_grad_norm()

        if getattr(get_args(), 'register_accuracy_hook', False):
            from PanGu.utils.acc_compare.api_dumper.context_manager import (
                APIDumpRecursionGuard,
                ModuleContextHook,
            )
            from PanGu.utils.acc_compare.reg_acc_hooks import log_optimizer_grad_stats_to_file

            with APIDumpRecursionGuard():
                log_optimizer_grad_stats_to_file(
                    self,
                    phase='optimizer_grad_pre_clip',
                )
            if ModuleContextHook.current_compute_phase == 'optimizer_grad_pre_clip':
                ModuleContextHook.set_optimizer_phase('optimizer_step_post')

        # Clip gradients.
        for optimizer in self.chained_optimizers:
            if hasattr(optimizer, 'is_stub_optimizer') and optimizer.is_stub_optimizer:
                continue
            parameters = optimizer.get_parameters()
            if len(parameters) == 0:
                continue
            if optimizer.config.clip_grad > 0.0:
                clip_grad_by_total_norm_fp32(
                    parameters,
                    max_norm=optimizer.config.clip_grad,
                    total_norm=grad_norm,
                    use_decoupled_grad=(
                        optimizer.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8
                    ),
                )

        # Count the zeros in the grads.
        num_zeros_in_grad = self.count_zeros() if self.config.log_num_zeros_in_grad else None

        # no update special add in pangu
        update_successful = False
        if not (math.isnan(grad_norm) or math.isinf(grad_norm)) and not anomaly_monitor.anomaly_detected:
            update_successful = self.step_with_ready_grads()

        return update_successful, grad_norm, num_zeros_in_grad

    def save_parameter_state(self, filename: str):
        """Save the distributed parameter states of all optimizers to a file.

        Args:
            filename (str): path to save parameter state to.
        """
        if len(self.chained_optimizers) == 1:
            optimizer = self.chained_optimizers[0]
            if not optimizer.is_stub_optimizer:
                optimizer.save_parameter_state(filename)
            return
        save_states = False
        states = []
        for optimizer in self.chained_optimizers:
            if optimizer.is_stub_optimizer:
                states.append(None)
                continue
            if hasattr(optimizer, 'get_parameter_state_dp_zero'):
                state_dict = optimizer.get_parameter_state_dp_zero()

                # Save checkpoint economically, only when DP rank = 0, state dict
                # needs to be saved.
                if optimizer.data_parallel_group.rank() == 0:
                    states.append(state_dict)
                    save_states = True
                else:
                    states.append(None)
            else:
                states.append(None)

        if save_states:
            torch.save(states, filename)

    def load_parameter_state(self, filename: str, *, update_legacy_format: bool = False):
        """Load the distributed parameter states of all optimizers from a file.

        Args:
            filename (str): path to load parameter state from.
        """
        if len(self.chained_optimizers) == 1:
            optimizer = self.chained_optimizers[0]
            if not optimizer.is_stub_optimizer:
                optimizer.load_parameter_state(
                    filename, update_legacy_format=update_legacy_format
                )
            return
        states = None
        for idx, optimizer in enumerate(self.chained_optimizers):
            if optimizer.is_stub_optimizer:
                continue
            if not hasattr(optimizer, 'load_parameter_state_from_dp_zero'):
                continue

            # Lazy loading checkpoint, state dict is needed only when DP rank = 0.
            if optimizer.data_parallel_group.rank() == 0 and states is None:
                states = torch.load(filename)

                # online transfer optimizer states from version 0.6 tor version 0.14.
                need_conversion = False
                for gbuf_idx, gbuf_range_maps in enumerate(optimizer.gbuf_ranges):
                    for dtype, _ in gbuf_range_maps.items():
                        try:
                            state_dict = states[idx]
                            _ = state_dict[gbuf_idx][dtype]["numel_unpadded"]
                        except KeyError:
                            need_conversion = True
                            break

                if need_conversion:
                    from PanGu.optimizer.dist_ckpt_convert import convert_state_dict_online
                    states = convert_state_dict_online(states)

            state_dict = states[idx] if states else None
            optimizer.load_parameter_state_from_dp_zero(
                state_dict, update_legacy_format=update_legacy_format
            )

    def _synchronize_steps(self):
        """
        Synchronize the step of all optimizers.
        TE FusedAdam will not accumulate "step" for empty param groups,
        so we need to align the step across param groups before saving and after loading.
        """

        steps = []
        for optimizer in self.chained_optimizers:
            if optimizer.is_stub_optimizer:
                continue
            for param_group in optimizer.optimizer.param_groups:
                if len(param_group['params']) > 0 and 'step' in param_group:
                    steps.append(param_group['step'])
        steps = list(set(steps))
        if len(steps) > 1:
            raise ValueError(f"steps should <= 1, but got {steps}")
        step = steps[0] if len(steps) == 1 else None
        for optimizer in self.chained_optimizers:
            if optimizer.is_stub_optimizer:
                continue
            for param_group in optimizer.optimizer.param_groups:
                param_group['step'] = step

        return step
