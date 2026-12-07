"""Average-query, single-centroid page routing for Video LoD."""

import ctypes
import hashlib
import os
import random
import sys
import time
from pathlib import Path

import torch

from .budget import (av_cross_page_bounds, coefficient_budget,
                     compact_local_page_lists, local_page_lists)
from .cuda_utils import check as _check


_modules = {}
_profile_calls = 0


def _page_layout(geometry):
    """Build the compact mandatory-page metadata shared by every layer."""
    cached = getattr(geometry, '_page_route_layout', None)
    if cached is not None:
        return cached
    sta = geometry.sta
    pages = sta.page_counts.numel()
    compact = compact_local_page_lists(geometry)
    mandatory = local_page_lists(geometry)[:pages]
    optional_counts = tuple(pages - len(row) for row in mandatory)
    width = max(1, max(map(len, compact)))
    device = sta.key_index.device
    cached = dict(
        local_ids=torch.tensor(
            [list(row) + [pages] * (width - len(row)) for row in compact],
            dtype=torch.int32, device=device),
        local_counts=torch.tensor([len(row) for row in compact],
                                  dtype=torch.int32, device=device),
        mandatory_counts=torch.tensor([len(row) for row in mandatory],
                                      dtype=torch.int32, device=device),
        optional_counts=optional_counts,
        cross_bounds=torch.tensor(av_cross_page_bounds(geometry),
                                  dtype=torch.int32, device=device),
        text_ids=torch.arange(pages, dtype=torch.int32,
                              device=device).to(torch.uint16))
    geometry._page_route_layout = cached
    return cached


def _module():
    from cuda.bindings import driver as cuda, nvrtc

    device = torch.cuda.current_device()
    if device in _modules:
        return _modules[device]
    source = Path(__file__).with_name('cuda').joinpath('page_route.cu').read_bytes()
    arch = torch.cuda.get_device_capability()
    include = (Path(sys.prefix) / 'lib'
        / f'python{sys.version_info.major}.{sys.version_info.minor}'
        / 'site-packages/nvidia/cu13/include')
    options = [f'--gpu-architecture=sm_{arch[0]}{arch[1]}'.encode(),
               b'--std=c++17', b'--use_fast_math',
               f'--include-path={include}'.encode()]
    digest = hashlib.sha256(
        source + repr((options, _check(nvrtc.nvrtcVersion()))).encode()
    ).hexdigest()[:24]
    cache = Path.home() / '.cache/video-lod/page-route'
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / (digest + '.cubin')
    if path.is_file():
        cubin = path.read_bytes()
    else:
        program = _check(nvrtc.nvrtcCreateProgram(source, b'page_route.cu', 0, [], []))
        try:
            status = nvrtc.nvrtcCompileProgram(program, len(options), options)
            log = b' ' * _check(nvrtc.nvrtcGetProgramLogSize(program))
            _check(nvrtc.nvrtcGetProgramLog(program, log))
            if int(status[0]):
                raise RuntimeError(log.decode(errors='replace'))
            cubin = b' ' * _check(nvrtc.nvrtcGetCUBINSize(program))
            _check(nvrtc.nvrtcGetCUBIN(program, cubin))
            path.write_bytes(cubin)
        finally:
            _check(nvrtc.nvrtcDestroyProgram(program))
    module = _check(cuda.cuModuleLoadData(cubin))
    functions = {name: _check(cuda.cuModuleGetFunction(module, name.encode()))
                 for name in ('page_route_score', 'page_route_allocate',
                              'page_route_priority_mask',
                              'page_route_threshold_mask',
                              'page_route_count_pairs')}
    _modules[device] = module, functions
    return _modules[device]


def _launch(name, grid, tensors, integers, *, threads=128, shared=0):
    from cuda.bindings import driver as cuda

    values = [ctypes.c_void_p(t.data_ptr()) for t in tensors]
    values += [ctypes.c_int(x) for x in integers]
    pointers = (ctypes.c_void_p * len(values))(
        *[ctypes.addressof(value) for value in values])
    function = _module()[1][name]
    if shared > 48 * 1024:
        _check(cuda.cuFuncSetAttribute(function,
            cuda.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            shared))
    _check(cuda.cuLaunchKernel(function, *grid, threads, 1, 1, shared,
          cuda.CUstream(torch.cuda.current_stream().cuda_stream),
          ctypes.addressof(pointers), 0))


def _allocate(priority, geometry, layout, *, prefix, allowance):
    sta = geometry.sta
    batch, heads, groups, priority_pages = priority.shape
    pages = sta.page_counts.numel()
    audio = sta.audio_pages
    if priority_pages != pages:
        raise ValueError('Q1/K1 routing requires one priority per AV page')
    exact_width = pages
    coarse_width = 1 + prefix + pages
    device = priority.device
    exact_ids = torch.empty((batch, heads, groups, exact_width),
                            device=device, dtype=torch.uint16)
    exact_counts = torch.empty((batch, heads, groups), device=device,
                               dtype=torch.int32)
    coarse = torch.empty((batch, heads, groups, coarse_width),
                         device=device, dtype=torch.int32)
    tensors = (priority, layout['local_ids'], layout['local_counts'],
               layout['cross_bounds'], sta.page_counts,
               exact_ids, exact_counts, coarse)
    sort_width = 1 << max(0, pages - 1).bit_length()
    if sort_width > 2048:
        raise ValueError('Page allocator supports at most 2048 AV pages')
    integers = (groups, pages, audio, prefix, sort_width,
                layout['local_ids'].shape[-1], exact_width,
                coarse_width, allowance)
    shared = (pages + 3) // 4 * 4 + sort_width * 6
    _launch('page_route_allocate', (groups, batch * heads, 1), tensors, integers,
            shared=shared)
    return exact_ids, exact_counts, coarse


class ThresholdAllocator:
    """Sampled per-head cutoffs with aggregate promotion-budget feedback."""

    def __init__(self, layers, sample_size=4096):
        if layers < 1 or sample_size < 2:
            raise ValueError('Threshold allocation requires positive layers and sample size')
        self.layers = int(layers)
        self.sample_size = int(sample_size)
        self.debt = None
        self.total_actual = None
        self.total_target_per_head = 0
        self.calls = 0

    def statistics(self):
        if self.debt is None:
            return dict(calls=0, sample_size=self.sample_size)
        actual = int(self.total_actual.sum().item())
        heads = self.total_actual.numel()
        target = self.total_target_per_head * heads
        return dict(calls=self.calls, sample_size=self.sample_size,
                    promoted_pages=actual, target_promoted_pages=target,
                    promotion_ratio=actual / target if target else 1.,
                    final_debt_per_head=self.debt.detach().cpu().tolist())


class PairCounter:
    """Opt-in GPU accumulator for run-wide valid pair equivalents."""

    def __init__(self):
        self.totals = None
        self.calls = 0

    def record(self, routes, geometry):
        ids, counts, coarse = routes
        batch, heads, groups = counts.shape
        sta = geometry.sta
        pages = sta.page_counts.numel()
        if self.totals is None:
            self.totals = torch.zeros(
                (batch * heads, 4), device=ids.device, dtype=torch.int64
            )
        elif self.totals.shape != (batch * heads, 4):
            raise ValueError('Pair-counter batch/head shape changed')
        _launch('page_route_count_pairs', (pages, batch * heads, 1),
            (ids, counts, coarse, sta.page_counts, self.totals),
            (groups, pages, sta.prefix, ids.shape[-1], coarse.shape[-1], sta.n))
        self.calls += 1

    def statistics(self):
        if self.totals is None:
            return dict(calls=0)
        exact, coarse, text, dense = self.totals.sum(0).cpu().tolist()
        total = exact + coarse + text
        return dict(
            calls=self.calls,
            exact_av_pairs=exact,
            coarse_av_pairs=coarse,
            exact_text_involving_pairs=text,
            total_pair_equivalents=total,
            dense_pairs=dense,
            exact_percent=100 * (exact + text) / dense,
            coarse_percent=100 * coarse / dense,
            total_percent=100 * total / dense,
            aggregation='sum over every head, layer, and sampled diffusion step',
            routing_work_included=False,
        )


def _threshold_samples(geometry, layout, sample_size):
    """Cache deterministic uniform samples of nonmandatory AV page pairs."""
    cache = layout.setdefault('threshold_samples', {})
    if sample_size in cache:
        return cache[sample_size]
    pages = geometry.sta.page_counts.numel()
    mandatory = local_page_lists(geometry)[:pages]
    optional_total = pages * pages - sum(map(len, mandatory))
    size = min(sample_size, optional_total)
    ranks = sorted(random.Random(0x10D).sample(range(optional_total), size))
    ids = []
    rank_index = 0
    seen = 0
    for group, row in enumerate(mandatory):
        blocked = set(row)
        for page in range(pages):
            if page in blocked:
                continue
            while rank_index < size and ranks[rank_index] == seen:
                ids.append(group * pages + page)
                rank_index += 1
            seen += 1
    if len(ids) != size:
        raise RuntimeError('Failed to construct threshold-allocation samples')
    result = (torch.tensor(ids, dtype=torch.int32,
                           device=geometry.sta.key_index.device), optional_total)
    cache[sample_size] = result
    return result


def _threshold_target(reference, geometry, layout, *, promotions, state, layer):
    batch, heads = reference.shape[:2]
    if not isinstance(state, ThresholdAllocator):
        raise ValueError('Threshold allocator state is required')
    if state.debt is None:
        state.debt = torch.zeros((batch, heads), device=reference.device,
                                 dtype=torch.float32)
        state.total_actual = torch.zeros((batch, heads), device=reference.device,
                                         dtype=torch.int64)
    elif state.debt.shape != (batch, heads):
        raise ValueError('Threshold allocator batch/head shape changed')
    sample_ids, optional_total = _threshold_samples(
        geometry, layout, state.sample_size)
    base = sum(min(count, promotions) for count in layout['optional_counts'])
    remaining = state.layers - (int(layer) % state.layers)
    target = (base - state.debt / remaining).clamp_(0, optional_total)
    return target, base, optional_total, sample_ids


def _threshold_cutoff(samples, target, optional_total):
    ordered = samples.sort(dim=-1, descending=True).values
    size = ordered.shape[-1]
    rank = (target * size / optional_total).round().to(torch.long).clamp_(0, size)
    lower = ordered.gather(-1, (rank - 1).clamp(0, size - 1).unsqueeze(-1)).squeeze(-1)
    upper = ordered.gather(-1, rank.clamp(0, size - 1).unsqueeze(-1)).squeeze(-1)
    cutoff = (lower + upper) * .5
    cutoff = torch.where(rank == 0, torch.full_like(cutoff, float('inf')), cutoff)
    return torch.where(rank == size, torch.full_like(cutoff, -float('inf')), cutoff)


def _threshold_outputs(reference, geometry, prefix):
    sta = geometry.sta
    batch, heads = reference.shape[:2]
    groups = sta.query_counts.numel()
    pages = sta.page_counts.numel()
    exact_width = pages
    coarse_width = 1 + prefix + pages
    exact_ids = torch.empty((batch, heads, groups, exact_width),
                            device=reference.device, dtype=torch.uint16)
    exact_counts = torch.empty((batch, heads, groups), device=reference.device,
                               dtype=torch.int32)
    coarse = torch.empty((batch, heads, groups, coarse_width),
                         device=reference.device, dtype=torch.int32)
    return exact_ids, exact_counts, coarse


def _finish_threshold(routes, geometry, layout, state, base):
    pages = geometry.sta.page_counts.numel()
    _, exact_counts, _ = routes
    actual = (exact_counts[:, :, :pages]
              - layout['mandatory_counts'][:pages]).sum(-1).to(torch.float32)
    state.debt.add_(actual - base)
    state.total_actual.add_(actual.to(torch.int64))
    state.total_target_per_head += base
    state.calls += 1
    return routes, base


def _compact_threshold(masks, reference, geometry, layout, *, prefix):
    sta = geometry.sta
    batch, heads, groups, words = masks.shape
    pages = sta.page_counts.numel()
    exact_ids, exact_counts, coarse = _threshold_outputs(
        reference, geometry, prefix)
    exact_width = pages
    coarse_width = 1 + prefix + pages
    tensors = (masks, layout['local_ids'], layout['local_counts'],
               layout['cross_bounds'], exact_ids, exact_counts, coarse)
    integers = (groups, pages, prefix, words,
                layout['local_ids'].shape[-1], exact_width, coarse_width)
    _launch('page_route_threshold_mask', (groups, batch * heads, 1),
            tensors, integers, shared=(pages + 3) // 4 * 4 + 40)
    return exact_ids, exact_counts, coarse


def _allocate_threshold_exact(priority, geometry, layout, *, prefix,
                              promotions, state, layer):
    batch, heads, groups, pages = priority.shape
    target, base, optional_total, sample_ids = _threshold_target(
        priority, geometry, layout, promotions=promotions, state=state,
        layer=layer)
    samples = priority.reshape(batch, heads, -1).index_select(
        -1, sample_ids.long())
    cutoff = _threshold_cutoff(samples, target, optional_total)
    words = (pages + 31) // 32
    masks = torch.empty((batch, heads, groups, words),
                        device=priority.device, dtype=torch.int32)
    _launch('page_route_priority_mask',
            ((groups * words + 3) // 4, batch * heads, 1),
            (priority, cutoff.reshape(-1), masks),
            (groups, pages, words))
    routes = _compact_threshold(
        masks, priority, geometry, layout, prefix=prefix)
    return _finish_threshold(routes, geometry, layout, state, base)


def route(query_mean, query_ratio, key_bank, value_bank, score_bank,
          key_mass, variance, geometry, *, coefficient, allocator,
          allocator_state=None, pair_counter=None, layer=0):
    """Rank each page by its corrected K centroid and read unpromoted pages once."""
    global _profile_calls
    profile = bool(os.getenv('VIDEO_LOD_PROFILE')) and _profile_calls == 10
    marks = []

    def mark(stage):
        if profile:
            torch.cuda.synchronize()
            marks.append((stage, time.perf_counter()))

    mark('start')
    sta = geometry.sta
    batch, heads = key_bank.shape[:2]
    groups = sta.query_counts.numel()
    pages = sta.page_counts.numel()
    prefix = sta.prefix
    layout = _page_layout(geometry)

    q = query_mean[:, :, :groups, 0].contiguous().reshape(
        batch * heads, groups, 128)
    page_keys = key_bank[:, :, prefix:prefix + pages].contiguous().reshape(
        batch * heads, pages, 128)
    budget = coefficient_budget(geometry, coefficient)
    allowance = budget['av_promotion_entries_per_query']
    if allocator == 'sort':
        dots = torch.bmm(q, page_keys.transpose(1, 2), out_dtype=torch.float32)
        priority = torch.empty((batch, heads, groups, pages),
                               device=q.device, dtype=torch.float32)
        _launch('page_route_score',
                ((groups * pages + 255) // 256, batch * heads, 1),
                (dots, query_ratio, key_mass, score_bank, variance, priority),
                (groups, pages, prefix), threads=256)
        mark('Q1 K1 page score')
        routes = _allocate(priority, geometry, layout, prefix=prefix,
                           allowance=allowance)
        routing = 'q1-k1-length-corrected-sort'
    elif allocator == 'threshold':
        dots = torch.bmm(q, page_keys.transpose(1, 2), out_dtype=torch.float32)
        _launch('page_route_score',
                ((groups * pages + 255) // 256, batch * heads, 1),
                (dots, query_ratio, key_mass, score_bank, variance, dots),
                (groups, pages, prefix), threads=256)
        priority = dots.reshape(batch, heads, groups, pages)
        routes, _ = _allocate_threshold_exact(priority, geometry, layout,
            prefix=prefix, promotions=budget['promoted_pages_per_query'],
            state=allocator_state, layer=layer)
        mark('Q1 K1 page score')
        routing = 'q1-k1-length-corrected-head-threshold'
    else:
        raise ValueError(f'Unknown page allocator: {allocator}')
    mark('global page allocation')
    if pair_counter is not None:
        pair_counter.record(routes, geometry)

    if os.getenv('VIDEO_LOD_STATS') and _profile_calls == 0:
        ids, counts, coarse = routes
        av_counts = counts[:, :, :pages]
        width = max(1, int(av_counts.max()))
        positions = torch.arange(width, device=ids.device)
        valid = positions.view(1, 1, 1, -1) < av_counts[..., None]
        page_ids = ids[:, :, :pages, :width].long().clamp_max(pages - 1)
        exact_keys = (sta.page_counts[page_ids] * valid).sum(-1)
        qpop = sta.query_counts.to(torch.float64)
        tokens = prefix + sta.n
        exact_pairs = (exact_keys.to(torch.float64) * qpop[:pages]).sum()
        coarse_pairs = (coarse[:, :, :pages, 0].to(torch.float64)
                        * qpop[:pages]).sum()
        text_pairs = batch * heads * qpop[pages:].sum() * tokens
        total = batch * heads * tokens * tokens
        print('VIDEO_LOD_STATS', dict(
            actual_percent=float((exact_pairs + coarse_pairs + text_pairs)
                                 / total * 100),
            exact_percent=float(exact_pairs / total * 100),
            coarse_percent=float(coarse_pairs / total * 100),
            text_query_percent=float(text_pairs / total * 100),
            routing=routing,
            exact_pages_mean=float(av_counts.float().mean()),
            coarse_rows_mean=float(coarse[:, :, :pages, 0].float().mean())),
            flush=True)
    if profile:
        print('VIDEO_LOD_PROFILE', {
            name: round((stamp - marks[index - 1][1]) * 1000, 3)
            for index, (name, stamp) in enumerate(marks) if index}, flush=True)
    _profile_calls += 1
    plan = dict(_reader_routes=routes, _text_page_ids=layout['text_ids'],
                routing=routing)
    return (key_bank, value_bank, score_bank), plan
