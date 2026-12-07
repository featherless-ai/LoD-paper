"""Shared CUDA status and H3 QKV validation for release readers."""

import torch


def check(result):
    if int(result[0]):
        raise RuntimeError(f'CUDA/NVRTC error: {result}')
    return result[1] if len(result) == 2 else result[1:]


def validate_inputs(q, k, v, geometry):
    if (q.shape != k.shape or q.shape != v.shape or q.ndim != 4
            or q.shape[-1] != 128 or q.shape[2] != geometry.prefix + geometry.n):
        raise ValueError('Expected matching [B,H,S,128] QKV and H3 AV geometry')
    if any(t.dtype != torch.bfloat16 or not t.is_cuda
           or t.device != geometry.sta.key_index.device
           or t.stride(-1) != 1 or t.data_ptr() % 16
           or any(s % 8 for s in t.stride()[:-1]) for t in (q, k, v)):
        raise ValueError('Expected aligned BF16 CUDA QKV on the geometry device')
