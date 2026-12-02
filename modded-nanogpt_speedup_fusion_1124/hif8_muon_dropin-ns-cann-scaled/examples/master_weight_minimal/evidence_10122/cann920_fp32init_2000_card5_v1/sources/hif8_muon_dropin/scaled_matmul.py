"""Requested-only cann_ops_nn scale-add, following the supplied PanGu contract."""

from functools import lru_cache
from typing import Callable

import torch


def get_scaled_add_matmul(dtype: torch.dtype = torch.bfloat16, *, probe_call=None) -> Callable:
    """Resolve on the current NPU; an optional validator owns probe eviction.

    Normal training caches successful probes per device/name/dtype. An explicit
    validator callback runs fresh probes and is never retained by the closure.
    """
    if dtype not in (torch.float16, torch.bfloat16):
        raise RuntimeError("PanGu scale-add requires FP16/BF16; set ns.backend=original to disable it")
    try:
        import torch_npu
        device_index = torch_npu.npu.current_device()
        device_name = torch_npu.npu.get_device_name(device_index)
    except Exception as error:
        raise RuntimeError("Cannot query the NPU for PanGu scale-add; set ns.backend=original") from error
    if not device_name.startswith(("Ascend950", "Ascend910_95")):
        raise RuntimeError("PanGu scale-add requires Ascend 950, got {}; set ns.backend=original".format(device_name))
    if probe_call is not None:
        return _probe_scaled_add_matmul(device_index, device_name, dtype, probe_call)
    return _resolve_scaled_add_matmul(device_index, device_name, dtype)


@lru_cache(maxsize=None)
def _resolve_scaled_add_matmul(device_index: int, device_name: str, dtype: torch.dtype) -> Callable:
    # functools does not cache an exception. Failed/ignored scaling cannot turn
    # into a silently cached substitute operator.
    return _probe_scaled_add_matmul(device_index, device_name, dtype)


def _probe_scaled_add_matmul(device_index, device_name, dtype, probe_call=None):
    package_version = "unavailable"
    try:
        import torch_npu
        import cann_ops_nn
        package_version = getattr(cann_ops_nn, "__version__", "unknown")
        vendor_matmul = cann_ops_nn.fused_matmul
        if not callable(vendor_matmul):
            raise TypeError("cann_ops_nn.fused_matmul is not callable")
        shape = (2, 16, 16)
        with torch.no_grad():
            x = torch.ones(shape, dtype=dtype, device="npu:{}".format(device_index))
            x2, addend = torch.ones_like(x), torch.ones_like(x)
            for alpha, beta in ((2.0, -3.0), (1.0, 2.0)):
                # All input/reference preparation precedes the validator's
                # flush, when supplied. Startup probes are not timed NS work.
                expected = torch.full_like(x, alpha * shape[-1] + beta)

                def exercise(alpha=alpha, beta=beta, expected=expected):
                    result = vendor_matmul(x, x2, x3=addend, alpha=alpha, beta=beta, fused_op_type="add")
                    torch_npu.npu.synchronize(device_index)
                    if not isinstance(result, torch.Tensor) or result.shape != shape:
                        raise RuntimeError("scale-add probe returned an invalid tensor/shape")
                    if result.dtype != dtype or result.device != x.device:
                        raise RuntimeError("scale-add probe changed dtype/device")
                    if not torch.equal(result, expected):
                        raise RuntimeError("scale-add probe did not implement alpha * (x @ x2) + beta * addend")
                    return result

                if probe_call is None:
                    exercise()
                else:
                    probe_call("cann_scaled:capability", exercise)
    except Exception as error:
        raise RuntimeError(
            "PanGu scale-add capability check failed: soc={}, device={}, dtype={}, cann_ops_nn={}. "
            "Requires fused_matmul(x, x2, x3=..., alpha=..., beta=..., fused_op_type='add') "
            "with non-unit scaling and contiguous 3D inputs. Install a compatible CANN/ops-nn build "
            "or set ns.backend=original. Cause: {}".format(device_name, device_index, dtype, package_version, error)
        ) from error

    def scaled_add_matmul(x, x2, addend, *, alpha, beta):
        tensors = (x, x2, addend)
        if any(not isinstance(tensor, torch.Tensor) for tensor in tensors):
            raise ValueError("Scaled-add matmul inputs must be tensors")
        if any(tensor.dim() != 3 or not tensor.is_contiguous() for tensor in tensors):
            raise ValueError("Scaled-add matmul requires contiguous non-transposed 3D inputs")
        if any(tensor.dtype != dtype for tensor in tensors):
            raise ValueError("Scaled-add matmul requires validated dtype {}".format(dtype))
        if any(tensor.device.type != "npu" or tensor.device.index != device_index for tensor in tensors):
            raise ValueError("Scaled-add matmul requires all inputs on validated NPU {}".format(device_index))
        if (x.shape[0] != x2.shape[0] or x.shape[2] != x2.shape[1]
                or addend.shape != (x.shape[0], x.shape[1], x2.shape[2])):
            raise ValueError("Scaled-add matmul requires matching nonempty batch/matmul/addend shapes")
        if any(size <= 0 for tensor in tensors for size in tensor.shape):
            raise ValueError("Scaled-add matmul requires matching nonempty batch/matmul/addend shapes")
        return vendor_matmul(x, x2, x3=addend, alpha=alpha, beta=beta, fused_op_type="add")

    scaled_add_matmul.capability_report = {
        "device": device_index, "soc": device_name, "dtype": str(dtype), "cann_ops_nn": package_version,
        "shape": [2, 16, 16], "alpha_beta": [[2.0, -3.0], [1.0, 2.0]],
        "scope": "basic API contract only; not NS accuracy, training-loss or performance acceptance",
    }
    return scaled_add_matmul
