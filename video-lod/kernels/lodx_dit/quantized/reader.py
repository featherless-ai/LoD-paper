"""JIT loader for the fused FP8/INT8 exact and coarse Video LoD reader."""

import hashlib
from pathlib import Path
import sys

import torch

from ..cuda_utils import check

_modules = {}


def reader_module(precision):
    from cuda.bindings import driver as cuda, nvrtc

    if precision not in ('fp8', 'int8'):
        raise ValueError('Expected FP8 or INT8 reader')
    device = torch.cuda.current_device()
    key = (device, precision)
    if key in _modules:
        return _modules[key]
    torch.cuda.current_stream()
    arch = torch.cuda.get_device_capability()
    if arch < (8, 9):
        raise ValueError('Quantized Video LoD requires SM89 or newer')
    fp8 = precision == 'fp8'
    coarse_ldmatrix = arch >= (12, 0)
    coarse_prefetch = not fp8 and coarse_ldmatrix
    root = Path(__file__).with_name('cuda')
    source = (root / 'comfy_kitchen' / 'exact_reader.cu').read_bytes()
    headers = {
        'layout.cuh': (root / 'comfy_kitchen' / 'layout.cuh').read_bytes(),
        'numeric.cuh': (root / 'comfy_kitchen' / 'numeric.cuh').read_bytes(),
        'coarse_tile.cuh': (root / 'coarse_tile.cuh').read_bytes(),
        'coarse_read.inc': (root / 'coarse_read.inc').read_bytes(),
    }
    headers['cstdint'] = (b'typedef signed char int8_t; typedef unsigned char uint8_t; '
        b'typedef short int16_t; typedef unsigned short uint16_t; typedef int int32_t; '
        b'typedef unsigned int uint32_t; typedef long long int64_t; '
        b'typedef unsigned long long uint64_t;')
    headers['type_traits'] = b''
    include = (Path(sys.prefix) / 'lib' /
        f'python{sys.version_info.major}.{sys.version_info.minor}' /
        'site-packages/nvidia/cu13/include')
    options = [b'-DREADER_MIN_CTAS=3',
        f'-DCOARSE_LDMATRIX={int(coarse_ldmatrix)}'.encode(),
        f'-DPORT_FP8={int(fp8)}'.encode(),
        f'--gpu-architecture=sm_{arch[0]}{arch[1]}{"a" if coarse_ldmatrix else ""}'.encode(),
        b'--std=c++17', b'--use_fast_math', b'--device-as-default-execution-space',
        f'--include-path={include}'.encode()]
    if coarse_prefetch:
        options.append(b'-DCOARSE_PREFETCH=1')
    cache = Path.home() / '.cache/video-lod/quantized'
    cache.mkdir(parents=True, exist_ok=True)
    compiled = {}
    for variant in ((0, 1) if fp8 else (-1,)):
        variant_options = options + [f'-DTEXT_QUERY={variant}'.encode()]
        digest = hashlib.sha256(source + b''.join(headers.values()) +
            repr((variant_options, check(nvrtc.nvrtcVersion()))).encode()).hexdigest()[:24]
        path = cache / (digest + '.cubin')
        if path.is_file():
            cubin = path.read_bytes()
        else:
            program = check(nvrtc.nvrtcCreateProgram(source, b'exact_reader.cu',
                len(headers), list(headers.values()), [name.encode() for name in headers]))
            try:
                status = nvrtc.nvrtcCompileProgram(program, len(variant_options), variant_options)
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
        compiled[variant] = (
            module, check(cuda.cuModuleGetFunction(module, b'quantized_lod_read')))
    result = dict(module=[entry[0] for entry in compiled.values()],
                  full=compiled[0 if fp8 else -1][1],
                  text=compiled[1][1] if fp8 else None)
    _modules[key] = result
    return result
