"""Explicit eager NPU oracle for the native-quantized master codec.

Quantization is the SAME installed torch_npu operator as the fused path. These
tensor gap/rho/merge operations are only an oracle, never an implicit fallback.
"""

import torch
import torch_npu
from .master_codec import MasterState, TILE, choose_scale


def decode_native(q):
    # HiF8 codepoints themselves are exactly representable in BF16. Only this
    # codepoint decode uses BF16; compensation and master math stay FP32.
    return torch_npu.npu_anti_quant(q.reshape(1,-1),
        torch.ones((1,1),dtype=torch.float32,device=q.device),
        dst_dtype=torch.bfloat16,src_dtype=torch_npu.hifloat8).float().reshape_as(q)


def gaps(qabs):
    safe=torch.where(qabs>0,qabs,torch.ones_like(qabs))
    exponent=((safe.contiguous().view(torch.int32)>>23)&255)-127
    def power(e): return ((e.to(torch.int32)+127)<<23).view(torch.float32)
    def mantissa(e):
        bits=torch.where(e.abs()<=7,2,1)
        bits=torch.where(e.abs()<=3,3,bits)
        return torch.where((e>=-22)&(e<=-16),0,bits)
    up=power(exponent-mantissa(exponent))
    down=torch.where(safe==power(exponent),power(exponent-1-mantissa(exponent-1)),up)
    return torch.where(exponent<=-22,safe,down),up


@torch.no_grad()
def split_reference(weight,scale):
    if not weight.numel():
        return MasterState(torch.empty_like(weight,dtype=torch.uint8),torch.empty_like(weight,dtype=torch.int16),
                           scale,torch.empty((0,8),dtype=torch.float32,device=weight.device))
    q=torch_npu.npu_quantize(weight.reshape(1,-1),scale.reshape(1),None,
                              torch_npu.hifloat8,axis=-1,div_mode=False).reshape_as(weight)
    qabs=decode_native(q).abs()
    scaled=(weight*scale).abs()
    down,up=gaps(qabs)
    delta=scaled-qabs
    half_width=torch.where(delta>=0,up,down)*.5
    rho=torch.where(qabs>0,torch.round(delta/half_width*32768).clamp(-32768,32767),0.).to(torch.int16)
    partials=torch.empty(((weight.numel()+TILE-1)//TILE,8),dtype=torch.float32,device=weight.device)
    return MasterState(q,rho,scale,partials)


@torch.no_grad()
def merge_reference(state):
    if not state.q.numel(): return torch.empty_like(state.q,dtype=torch.float32)
    q=decode_native(state.q)
    down,up=gaps(q.abs())
    r=state.rho.float()
    half_width=torch.where(r>=0,up,down)*.5
    restored=torch.where(q!=0,q.abs()+r*(1./32768)*half_width,0.)
    return torch.where(q<0,-restored,restored)/state.scale


@torch.no_grad()
def update_reference_(state,update,*,lr,adjusted_lr,weight_decay=.1,next_scale=None):
    master=merge_reference(state)
    master.mul_(1.-lr*weight_decay).add_(update,alpha=-adjusted_lr)
    target=state.scale if next_scale is None else next_scale
    packed=split_reference(master,target)
    state.q,state.rho,state.scale=packed.q,packed.rho,packed.scale
    state.version+=1
    return master


@torch.no_grad()
def update_current_reference_(state,update,*,lr,adjusted_lr,weight_decay=.1,target_amax=15.):
    master=merge_reference(state)
    master.mul_(1.-lr*weight_decay).add_(update,alpha=-adjusted_lr)
    packed=split_reference(master,choose_scale(master,target_amax))
    state.q,state.rho,state.scale=packed.q,packed.rho,packed.scale
    state.version+=1
    return master
