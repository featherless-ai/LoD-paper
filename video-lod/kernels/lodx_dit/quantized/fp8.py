"""Use compact routed coarse banks with the fused FP8 LoD reader.

Routing and coarse K/V construction stay BF16.
Only the final exact and coarse attention operands are quantized to FP8.
"""
import torch

from . import prepare as quantized_prepare
from ..sta_bf16 import prepare as prepare_bf16


def _quantize_bank(bank, value_scale, geometry):
    key, value, scores = bank
    if (key.shape != value.shape or key.shape[:3] != scores.shape[:3]
            or scores.shape[-1] != 2 or key.shape[-1] != 128
            or key.dtype != torch.bfloat16 or value.dtype != torch.bfloat16
            or scores.dtype != torch.float32 or not key.is_contiguous()
            or not value.is_contiguous() or not scores.is_contiguous()):
        raise ValueError('Expected contiguous BF16 coarse K/V and FP32 scores')
    if value_scale.shape != (*key.shape[:2], 5, 128):
        raise ValueError('Expected five per-head, per-channel FP8 V scales')
    k = key.float()
    scale = (k.abs().amax(-1) / 8).clamp_min(1e-8)
    codes = (k / scale[..., None]).to(torch.float8_e4m3fn)
    decoded = codes.float()
    numerator = (k * decoded).sum(-1)
    denominator = decoded.square().sum(-1)
    scale = torch.where(denominator > 0, numerator / denominator.clamp_min(1e-12), scale).clamp_min(1e-8)
    channels = torch.arange(128, device=k.device)
    physical = (channels // 32) * 32 + 8 * ((channels % 16) // 4) + 4 * ((channels % 32) // 16) + channels % 4
    ck = codes.view(torch.uint8).index_select(-1,torch.argsort(physical)).contiguous()
    sta = geometry.sta
    groups = torch.empty(key.shape[2], device=key.device, dtype=torch.long)
    groups[:sta.prefix] = 0
    groups[sta.prefix:sta.prefix + sta.audio_pages] = 3
    groups[sta.prefix + sta.audio_pages:] = 4
    cv_scale = value_scale.index_select(2, groups)
    cv = (value.float() / cv_scale).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
    cs = torch.stack((scale, scores[..., 1]), -1).contiguous()
    return ck, cv, cs


def from_bf16(reader, plan, q, k, v, geometry):
    """Quantize one already-routed coarse read without changing its lists."""
    maxima = quantized_prepare.value_statistics(v, geometry)[1]
    value_scale = quantized_prepare.grouped_value_scales(
        maxima, reader.bank[1], geometry, precision='fp8')
    bank = _quantize_bank(reader.bank, value_scale, geometry)
    packed = quantized_prepare.prepare(q, k, v, geometry, plan,
                                      coarse_buffers=bank, value_scale=value_scale,
                                      precision='fp8', scale_mode='fitted')
    return packed, plan


def prepare(q, k, v, geometry, *, coefficient=16., **route_options):
    """Prepare one QKV layer with BF16 routing and FP8 final attention."""
    reader, plan = prepare_bf16(q, k, v, geometry, coefficient=coefficient,
                                **route_options)
    return from_bf16(reader, plan, q, k, v, geometry)
