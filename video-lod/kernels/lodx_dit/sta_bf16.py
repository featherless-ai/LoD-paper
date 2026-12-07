"""BF16 coarse construction and exact/coarse reader for Video LoD."""

import ctypes
import math
import os
import time

import torch

from .bf16_prepare import launch
from .cuda_utils import validate_inputs


_profile_calls = 0


class Bf16LodReader:
    def __init__(self, q, k, v, geometry, bank, routes, text_ids):
        self.q, self.k, self.v = q, k, v
        self.geometry = geometry
        self.bank, self.routes = bank, routes
        self.text_ids = text_ids

    def __call__(self, *, output):
        from .bf16_read import read
        read(self, output)
        if getattr(self, '_profile_marks', None):
            torch.cuda.synchronize()
            marks = self._profile_marks + [('read', time.perf_counter())]
            print('VIDEO_LOD_BF16_PROFILE', {
                name: round((stamp - marks[index - 1][1]) * 1000, 3)
                for index, (name, stamp) in enumerate(marks) if index},
                flush=True)
            self._profile_marks = None


def _root_log_population(geometry):
    cached = getattr(geometry, '_root_log_population', None)
    if cached is not None:
        return cached
    counts = geometry.sta.page_counts.cpu().tolist()
    values = torch.tensor([math.log2(int(n)) for n in counts], dtype=torch.float32)
    geometry._root_log_population = values.to(geometry.sta.key_index.device)
    return geometry._root_log_population


def prepare(q, k, v, geometry, *, coefficient=16., allocator,
            allocator_state=None, pair_counter=None, layer=0):
    """Build BF16 coarse K/V rows and emit the reader's page lists."""
    global _profile_calls
    profile = bool(os.getenv('VIDEO_LOD_PROFILE')) and _profile_calls == 10
    marks = []

    def mark(stage):
        if profile:
            torch.cuda.synchronize()
            marks.append((stage, time.perf_counter()))

    mark('start')
    validate_inputs(q, k, v, geometry)
    sta = geometry.sta
    b, h = q.shape[:2]
    p, prefix = sta.page_counts.numel(), sta.prefix
    if p >= 65536 or len(sta.buckets) != 1 \
            or sta.buckets[0].m != 64 or not sta.text_full:
        raise ValueError('Video LoD requires Q64, cubic KV64 and full text')
    t = sta.buckets[0].query_index.numel()
    groups = t // 64
    empty = lambda shape, dtype: torch.empty(shape, device=q.device, dtype=dtype)
    strides = lambda x: [ctypes.c_longlong(s) for s in x.stride()[:3]]

    qp = empty((b, h, (groups + 15) // 16 * 16, 1, 128), torch.bfloat16)
    qr = empty((b, h, groups), torch.float32)
    launch('pack_q_root_bf16', (groups, b * h, 1),
        (q, sta.buckets[0].query_index, t, h, *strides(q),
         qp, qp.shape[2], qr))
    mark('pack query and query centroid')

    variance = empty((b, h, p), torch.float32)
    ck = empty((b, h, prefix + p, 128), torch.bfloat16)
    cv = torch.empty_like(ck)
    cs = empty((b, h, prefix + p, 2), torch.float32)
    ki = empty((b, h, p * 64, 128), torch.bfloat16)
    vi = torch.empty_like(ki)
    key_mass = empty((b, h, p), torch.float32)
    launch('build_root_bf16', (p, b * h, 1),
        (k, v, sta.key_index, _root_log_population(geometry),
         ck, cv, cs, p, sta.audio_pages, prefix, h,
         *strides(k), *strides(v), ki, vi, variance, key_mass))
    mark('build page centroids and pack K/V')
    if prefix:
        launch('pack_text_bf16', ((prefix + 7) // 8, b * h, 1),
               (k, v, ck, cv, cs, p, prefix, h, *strides(k), *strides(v)))
    mark('pack text')

    from .page_route import route
    bank, plan = route(qp, qr, ck, cv, cs, key_mass, variance, geometry,
                       coefficient=coefficient, allocator=allocator,
                       allocator_state=allocator_state, pair_counter=pair_counter,
                       layer=layer)
    mark('route pages')
    reader = Bf16LodReader(q, ki, vi, geometry,
                           bank, plan['_reader_routes'], plan['_text_page_ids'])
    reader._profile_marks = marks
    _profile_calls += 1
    return reader, plan
