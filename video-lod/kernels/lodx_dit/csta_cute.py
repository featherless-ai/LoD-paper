"""Aligned 4x4x4 video pages and the two CuTe preparation kernels in use."""

from dataclasses import dataclass
import itertools
import math

import torch

_compiled = {}


@dataclass
class QueryBucket:
    m: int
    query_index: torch.Tensor


def make_video_key_index(grid, prefix, *, device):
    """Page-ordered indices for 4×4×4 video cubes with clipped edge pages."""
    grid = tuple(grid)
    if len(grid) != 3 or any(g < 1 for g in grid) or prefix < 0:
        raise ValueError('Expected a nonempty three-dimensional video grid')
    t, y, x = grid
    keys = []
    for origin in itertools.product(*(range(0, g, 4) for g in grid)):
        for offset in itertools.product(range(4), repeat=3):
            z, yy, xx = (a + b for a, b in zip(origin, offset))
            keys.append(prefix + (z * y + yy) * x + xx
                        if z < t and yy < y and xx < x else -1)
    return torch.tensor(keys, dtype=torch.int32, device=device)


def _arg(tensor):
    from cutlass.cute.runtime import from_dlpack
    return from_dlpack(tensor, assumed_align=math.gcd(16, tensor.data_ptr()))


def _launch(kind, tensors):
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda
    from .cute.csta_prep import GatherRows
    from .cute.sta_moments import ValueVariance

    if kind not in ('gather', 'value_variance'):
        raise ValueError('Only gather and V-variance are used by Video LoD')
    key = (kind, tuple((tuple(t.shape), tuple(t.stride()), t.dtype, t.device)
                       for t in tensors))
    args = (tuple(_arg(t) for t in tensors) +
            (cuda.CUstream(torch.cuda.current_stream().cuda_stream),))
    compiled = _compiled.get(key)
    if compiled is None:
        compiled = cute.compile(GatherRows() if kind == 'gather' else ValueVariance(), *args)
        _compiled[key] = compiled
    compiled(*args)


def gather(src, index):
    out = torch.empty((src.shape[0], src.shape[1], index.numel(), src.shape[-1]),
                      device=src.device, dtype=src.dtype)
    _launch('gather', (src, index, out))
    return out


def value_variance(value, index, output):
    _launch('value_variance', (value, index, output))
