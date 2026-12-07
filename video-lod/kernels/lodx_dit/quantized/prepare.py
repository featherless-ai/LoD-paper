"""Direct FP8/INT8 packing for compact Video LoD routes."""

import ctypes
import hashlib
import math
from pathlib import Path
import sys

import torch

from ..cuda_utils import check, validate_inputs
from .reader import reader_module

_modules = {}
_stats_compiled = {}


def _cute_arg(tensor):
    from cutlass.cute.runtime import from_dlpack
    return from_dlpack(tensor, assumed_align=math.gcd(16, tensor.data_ptr()))


_USED_KERNELS = ('pack_qk_quantized', 'pack_v_quantized')


def _module(scale_mode='absmax', precision='fp8'):
    from cuda.bindings import driver as cuda, nvrtc
    device = torch.cuda.current_device()
    if precision not in ('fp8', 'int8') or scale_mode not in ('absmax', 'fitted'):
        raise ValueError('Expected FP8/INT8 with absmax or fitted Q/K scales')
    if precision == 'int8' and scale_mode != 'absmax':
        raise ValueError('INT8 uses absmax Q/K scales')
    key = (device, scale_mode, precision)
    if key in _modules:
        return _modules[key]
    torch.cuda.current_stream()
    arch = torch.cuda.get_device_capability()
    if arch < (8, 9):
        raise ValueError('Quantized Video LoD requires SM89 or newer')
    root = Path(__file__).with_name('cuda')
    source = (root / 'quantized_prepare.cu').read_bytes()
    headers = {'vtranspose.cuh': (root / 'comfy_kitchen' / 'vtranspose.cuh').read_bytes()}
    include = (Path(sys.prefix) / 'lib'
        / f'python{sys.version_info.major}.{sys.version_info.minor}'
        / 'site-packages/nvidia/cu13/include')
    options = [f'-DPREP_INT8={int(precision == "int8")}'.encode(),
        f'-DFIT_QK_SCALE={int(scale_mode == "fitted")}'.encode(),
        f'--gpu-architecture=sm_{arch[0]}{arch[1]}'.encode(), b'--std=c++17',
        b'--use_fast_math', b'--device-as-default-execution-space',
        f'--include-path={include}'.encode()]
    digest = hashlib.sha256(source + b''.join(headers.values()) +
        repr((options, check(nvrtc.nvrtcVersion()))).encode()).hexdigest()[:24]
    cache = Path.home() / '.cache/video-lod/quantized'
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / (digest + '.cubin')
    if path.is_file():
        cubin = path.read_bytes()
    else:
        program = check(nvrtc.nvrtcCreateProgram(source, b'quantized_prepare.cu',
            len(headers), list(headers.values()), [name.encode() for name in headers]))
        try:
            status = nvrtc.nvrtcCompileProgram(program, len(options), options)
            log = b' ' * check(nvrtc.nvrtcGetProgramLogSize(program))
            check(nvrtc.nvrtcGetProgramLog(program, log))
            if int(status[0]):
                raise RuntimeError(log.decode(errors='replace'))
            cubin = b' ' * check(nvrtc.nvrtcGetCUBINSize(program))
            check(nvrtc.nvrtcGetCUBIN(program, cubin))
            path.write_bytes(cubin)
        finally:
            check(nvrtc.nvrtcDestroyProgram(program))
    module = check(cuda.cuModuleLoadData(cubin))
    result = {name: check(cuda.cuModuleGetFunction(module, name.encode()))
              for name in _USED_KERNELS}
    result['module'] = module
    _modules[key] = result
    return result


def launch(name, grid, args, *, threads=128, scale_mode='absmax', precision='fp8'):
    from cuda.bindings import driver as cuda
    values = [ctypes.c_void_p(x.data_ptr()) if isinstance(x, torch.Tensor) else
              x if isinstance(x, ctypes._SimpleCData) else ctypes.c_int(x)
              for x in args]
    pointers = (ctypes.c_void_p * len(values))(*[ctypes.addressof(x) for x in values])
    check(cuda.cuLaunchKernel(_module(scale_mode, precision)[name], *grid,
        threads, 1, 1, 0, cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        ctypes.addressof(pointers), 0))


def value_statistics(value, geometry):
    """Return per-page V variance and channel maxima for grouped scaling."""
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda
    from ..cute.sta_moments import ValueVarianceAndMax

    b, h = value.shape[:2]
    sta = geometry.sta
    pages = sta.page_counts.numel()
    variance = torch.empty((b, h, pages), device=value.device, dtype=torch.float32)
    maxima = torch.empty((b, h, pages + (sta.prefix + 63) // 64, 128),
                         device=value.device, dtype=torch.float32)
    tensors = (value, sta.key_index, variance, maxima)
    key = (sta.prefix, tuple((tuple(x.shape), tuple(x.stride()), x.dtype, x.device)
                             for x in tensors))
    arguments = (tuple(_cute_arg(x) for x in tensors) +
                 (cuda.CUstream(torch.cuda.current_stream().cuda_stream),))
    compiled = _stats_compiled.get(key)
    if compiled is None:
        compiled = cute.compile(ValueVarianceAndMax(sta.prefix), *arguments)
        _stats_compiled[key] = compiled
    compiled(*arguments)
    return variance, maxima


def grouped_value_scales(maxima, coarse_value, geometry, *, precision='fp8'):
    """Build exact text/audio/video and coarse audio/video V scales."""
    sta = geometry.sta
    pages = sta.page_counts.numel()
    audio = sta.audio_pages
    prefix = sta.prefix
    if (maxima.shape[:2] != coarse_value.shape[:2]
            or maxima.shape[2] != pages + (prefix + 63) // 64
            or maxima.shape[-1] != 128
            or coarse_value.shape[2:] != (prefix + pages, 128)):
        raise ValueError('Grouped V statistics do not match the compact page bank')
    zero = torch.zeros_like(maxima[:, :, 0])

    def peak(x):
        return x.amax(2) if x.shape[2] else zero

    exact_text = peak(maxima[:, :, pages:])
    exact_audio = peak(maxima[:, :, :audio])
    exact_video = peak(maxima[:, :, audio:pages])
    coarse_audio = peak(coarse_value[:, :, prefix:prefix + audio].float().abs())
    coarse_video = peak(coarse_value[:, :, prefix + audio:].float().abs())
    value_range = 2. if precision == 'fp8' else 127.
    return (torch.stack((exact_text, exact_audio, exact_video,
                         coarse_audio, coarse_video), 2) / value_range
            ).clamp_min_(1e-8).contiguous()


def prepare(q, k, v, geometry, plan, *, coarse_buffers,
            value_scale, precision='fp8', scale_mode='absmax'):
    """Pack full QKV and attach direct page lists plus quantized coarse K/V."""
    from .lod import LodPort

    validate_inputs(q, k, v, geometry)
    sta = geometry.sta
    b, h, n, _ = q.shape
    t = sta.buckets[0].query_index.numel()
    tp = sta.key_index.numel()
    groups = t // 64
    pages = tp // 64
    if len(sta.buckets) != 1 or sta.buckets[0].m != 64 or pages >= 65536:
        raise ValueError('Expected one Q64 bucket and fewer than 65536 KV pages')
    direct = plan['_reader_routes']
    exact_width = direct[0].shape[-1]
    coarse_width = direct[2].shape[-1]
    expected = ((b, h, groups, exact_width), (b, h, groups),
                (b, h, groups, coarse_width))
    if (len(direct) != 3 or
            any(x.shape != shape or x.dtype != dtype or not x.is_contiguous()
                for x, shape, dtype in zip(direct, expected,
                                           (torch.uint16, torch.int32, torch.int32)))):
        raise ValueError('Expected compact BHGC routes')
    ck, cv, cs = coarse_buffers
    if (ck.shape != (b, h, sta.prefix + pages, 128)
            or cv.shape != ck.shape or cs.shape != (*ck.shape[:3], 2)
            or any(x.dtype != torch.uint8 or not x.is_contiguous() for x in (ck, cv))
            or cs.dtype != torch.float32 or not cs.is_contiguous()
            or value_scale.shape != (b, h, 5, 128) or value_scale.dtype != torch.float32):
        raise ValueError('Expected compact quantized K/V bank and five V scales')
    empty = lambda shape, dtype: torch.empty(shape, device=q.device, dtype=dtype)
    reader = LodPort.__new__(LodPort)
    reader.b, reader.h, reader.n = b, h, n
    reader.qindex = sta.buckets[0].query_index
    reader.t, reader.tp, reader.g = t, tp, groups
    reader.ntb = exact_width
    reader.text_ids = plan['_text_page_ids']
    reader.tail_group = sta.audio_pages - 1
    reader.audio_pages = sta.audio_pages
    reader.prefix = sta.prefix
    qi = empty((b, t, h, 128), torch.uint8)
    qs = empty((b, t, h), torch.float32)
    ki = empty((b, h, tp, 128), torch.uint8)
    ks = empty((b, h, tp, 2), torch.float32)
    vt = empty((b, h, 128, tp), torch.uint8)
    strides = lambda x: [ctypes.c_longlong(s) for s in x.stride()[:3]]
    launch('pack_qk_quantized', (t // 64, b * h, 1),
           (q, reader.qindex, qi, qs, t, h, 0, *strides(q)),
           precision=precision, scale_mode=scale_mode)
    launch('pack_qk_quantized', (pages, b * h, 1),
           (k, sta.key_index, ki, ks, tp, h, 1, *strides(k)),
           precision=precision, scale_mode=scale_mode)
    launch('pack_v_quantized', ((tp + 255) // 256, b * h, 1),
           (v, value_scale, sta.key_index, vt, tp, h, *strides(v),
            sta.audio_pages),
           threads=256, precision=precision, scale_mode=scale_mode)
    reader.buffers = [qi, qs, ki, ks, vt, value_scale, direct[0], direct[1]]
    reader.coarse_buffers = (ck, cv, cs, direct[2])
    reader.coarse_module = reader_module(precision)
    return reader
