"""联合压缩：HiF8 momentum + HiF8/INT16 master；更新计算保持 FP32。

NS 默认保持 BF16，HiF8 Gram 为独立开关。momentum producer 固定 gamma=2.5、
group=128。state_m / ns_m / master encoding scale 是三个不同的量。
"""

import math

import torch
import torch_npu

from .master_weight import MasterWeight, merge_master, split_master, validate_scale


@torch.no_grad()
def prepare_ns_input(q, scale, grad, *, producer, beta=0.95, state_m=15., ns_out=None, inplace=False):
    """返回 (新 HiF8 q, 新 FP32 scale, BF16 NS 输入)，默认不改写旧 q/scale；inplace=True 原地提交新状态。

    q 是 uint8 载体；每 128 个元素一个 scale。ns_out 支持直接写通信 buffer。
    """
    if (grad.device.type != "npu" or grad.dtype != torch.float32
            or not grad.is_contiguous() or grad.numel() == 0 or grad.numel() % 128):
        raise ValueError("producer 要求非空连续 NPU FP32 grad，元素数为 128 的倍数")
    if (q.dtype != torch.uint8 or q.numel() != grad.numel()
            or q.device != grad.device or not q.is_contiguous()):
        raise ValueError("q 应为连续 uint8 HiF8 载体，与 grad 同 device/元素数")
    if (scale.dtype != torch.float32 or scale.numel() != grad.numel() // 128
            or scale.device != grad.device or not scale.is_contiguous()):
        raise ValueError("每 128 个 momentum 元素需要一个同 device 的连续 FP32 scale")
    if not math.isfinite(state_m) or not 0 <= state_m <= 32768:
        raise ValueError("state_m 应在 [0, 32768]，0 表示原生最大值")
    if ns_out is None:
        ns_out = torch.empty_like(grad, dtype=torch.bfloat16)
    if (ns_out.shape != grad.shape or ns_out.dtype != torch.bfloat16
            or ns_out.device != grad.device or not ns_out.is_contiguous()):
        raise ValueError("ns_out 必须与 grad 同 shape/device，并为连续 BF16")

    # [已融合] 同一个 EasyASC AIV kernel：
    #   旧 HiF8 -> BF16 反量化舍入 -> FP32 逆 companding -> momentum
    #   momentum_new = momentum * beta + grad                 (FP32)
    #   ns_out       = grad.add(momentum_new, alpha=beta).bfloat16()
    #   momentum_new -> gamma=2.5 companding -> BF16 舍入 -> 新 HiF8
    # NS 用本次尚未重新量化的 momentum_new；q_new 留给下一步，不再读回算本步 NS。
    grouped_grad = grad.view(-1, 128)
    q_new = q.view(-1,128) if inplace else torch.empty(grouped_grad.shape, device=grad.device, dtype=torch.uint8)
    scale_new = scale.view(1,-1) if inplace else torch.empty((1, grouped_grad.shape[0]), device=grad.device, dtype=torch.float32)
    producer.momentum_easyasc_producer(
        q.view(-1, 128), scale.view(1, -1), grouped_grad,
        q_new, scale_new, ns_out.view(-1, 128), grouped_grad.shape[0],
        beta, 32768. if state_m == 0 else state_m,
    )
    # [通信边界 1] 当前发送的仍是 BF16 NS 输入；HiF8 状态不减少这段通信量。
    return q_new, scale_new.view(-1), ns_out


@torch.no_grad()
def newton_schulz(ns_input, *, use_hif8_gram=False, ns_m=15.):
    """默认 BF16 NS，隔离状态压缩成本；可独立启用五轮 HiF8 Gram。"""
    if ns_input.ndim != 2 or ns_input.dtype != torch.bfloat16:
        raise ValueError("NS 输入应为通信完成后的 2D BF16 矩阵")
    transposed = ns_input.shape[0] > ns_input.shape[1]
    x = ns_input.mT if transposed else ns_input
    x = x / (torch.norm(x, dim=[-2, -1], keepdim=True) + 1e-7)

    for a, b, c in (
        (4.0848, -6.8946, 2.9270),
        (3.9505, -6.3029, 2.6377),
        (3.7418, -5.5913, 2.3037),
        (2.8769, -3.1427, 1.2046),
        (2.8366, -3.0525, 1.2012),
    ):
        # [与 BF16 版的 NS 差别] 行 scale = row_amax / ns_m；这里不做 companding。
        if use_hif8_gram:
            q_x, row_scale = torch_npu.npu_dynamic_quant(
                x.contiguous(), dst_type=torch_npu.hifloat8,
                quant_mode="pertoken", dst_type_max=ns_m,
            )
        # gram[i,j] = sum_k q_x[i,k]*q_x[j,k] * row_scale[i]*row_scale[j]
        # 缩放还原已在 quant_matmul 内完成，直接输出 BF16，不另起反量化 kernel。
            gram = torch_npu.npu_quant_matmul(
                q_x, q_x.mT, row_scale.reshape(-1), pertoken_scale=row_scale.reshape(-1),
                x1_dtype=torch_npu.hifloat8, x2_dtype=torch_npu.hifloat8,
                output_dtype=torch.bfloat16,
            )
        else:
            gram = x @ x.mT
        # [已融合] 与 BF16 版保持相同的两处 matmul + 矩阵加法。
        polynomial = torch_npu.npu_fused_matmul(
            c * gram, gram, x3=b * gram, fused_op_type="add",
        )
        x = torch_npu.npu_fused_matmul(
            polynomial, x, x3=a * x, fused_op_type="add",
        )
    # [通信边界 2] 输出仍为 BF16，按原路由回传给参数分片的持有者。
    return x.mT if transposed else x


@torch.no_grad()
def initialize_master_weights(weight, *, weight_scale=None, weight_amax=15.):
    """Checkpoint/Warmup 切换时一次初始化；成功后由调用方释放 FP32 backing。

    返回 MasterWeight(q:uint8 HiF8载体, rho:int16, scale:FP32标量)。
    q 供前后向直接复用，GEMM 的反量化因子是 1 / scale；rho 不参与 GEMM。
    """
    state = split_master(weight, scale=weight_scale, target_amax=weight_amax)
    validate_scale(state.scale, weight)
    if not bool((torch.isfinite(weight).all() & torch.isfinite(state.scale).all()
                 & torch.isfinite(merge_master(state)).all()).item()):
        raise ValueError("master 初始化要求有限权重和不溢出的编码 scale")
    return state


@torch.no_grad()
def update_master_weights_(state, update, *, lr, adjusted_lr, weight_decay=0.1,
                           kernel=None, weight_scale=None, amax_out=None):
    """旧 q/rho/scale -> FP32 merge/decay/update -> 新 q/rho/scale。

    kernel 非空时用 EasyASC Kernel B，不生成完整 FP32 master 临时量。
    kernel=None 是数值参考，不能拿来代表融合耗时。weight_scale 必须已在初始化/
    定标边界验证为同 device 的正 2 次幂；它只用于本次编码，旧 scale 用于解码。
    amax_out 是每 tile 最大值，供后续 DS/MAX 调度；更新后的 q/rho 每步都重编码。
    首轮计时固定 scale，动态重定标及跨 rank MAX 需另行计入实际完整 step。
    """
    if not isinstance(state, MasterWeight):
        raise TypeError("HiF8 master 路径需要 MasterWeight(q, rho, scale)，FP32 对照使用 bf16.py")
    if state.format_version != 1:
        raise ValueError("不支持该 master state 格式版本，先做显式迁移")
    if (update.device.type != "npu" or update.dtype != torch.bfloat16
            or state.q.shape != update.shape or state.q.device != update.device
            or state.q.dtype != torch.uint8 or state.rho.dtype != torch.int16
            or state.rho.shape != state.q.shape or state.rho.device != update.device
            or not all(t.is_contiguous() for t in (state.q, state.rho, update))):
        raise ValueError("Kernel B 要求同 shape/device 的连续 HiF8载体、INT16 rho、BF16 update")
    next_scale = state.scale if weight_scale is None else weight_scale
    for s in (state.scale, next_scale):
        if s.dtype != torch.float32 or s.numel() != 1 or s.device != update.device or not s.is_contiguous():
            raise ValueError("旧/新 weight scale 必须为同 device 的连续 FP32 标量")
    if kernel is None:
        master = merge_master(state)                  # 参考路径临时 FP32，绝不先转 BF16
        master.mul_(1.0 - lr * weight_decay)
        master.add_(update, alpha=-adjusted_lr)
        encoded = split_master(master, scale=next_scale)
        state.q.copy_(encoded.q)
        state.rho.copy_(encoded.rho)
    else:
        if update.numel() == 0 or update.numel() % 128:
            raise ValueError("首版融合 Kernel B 要求元素数为非零的 128 倍数")
        tiles = (update.numel() + 8191) // 8192
        if amax_out is None:
            amax_out = torch.empty((tiles * 8,), dtype=torch.float32, device=update.device)
        if (amax_out.dtype != torch.float32 or amax_out.device != update.device
                or not amax_out.is_contiguous() or amax_out.numel() < tiles * 8):
            raise ValueError("amax_out 需要足够的连续 NPU FP32 tile 统计空间")
        kernel.master_hif8_commit(state.scale, next_scale, update.view(-1),
                                 state.q.view(-1), state.rho.view(-1), amax_out.view(-1),
                                 update.numel(), 1.0 - lr * weight_decay, -adjusted_lr)
    state.scale = next_scale
    state.version += 1
    # [通信边界 3] 只发新 q；rho 留在 optimizer shard。前向引用必须绑定本版本 scale。
    # 所有本步 backward/recompute 和旧 q 通信读完后才允许原地覆盖；skip step 不调用。
    return state
