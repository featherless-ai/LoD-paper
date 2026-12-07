"""Compile and launch the standalone BF16 Video LoD preparation kernels."""

import ctypes
import hashlib
from pathlib import Path
import sys

import torch

from .cuda_utils import check


_modules = {}
_KERNELS = ('pack_q_root_bf16', 'build_root_bf16', 'pack_text_bf16')


def _module():
    from cuda.bindings import driver as cuda, nvrtc

    device = torch.cuda.current_device()
    if device in _modules:
        return _modules[device]
    torch.cuda.current_stream()
    arch = torch.cuda.get_device_capability()
    if arch < (8, 0):
        raise ValueError('BF16 Video LoD requires SM80 or newer')
    source = Path(__file__).with_name('cuda').joinpath('bf16_prepare.cu').read_bytes()
    include = (Path(sys.prefix) / 'lib'
        / f'python{sys.version_info.major}.{sys.version_info.minor}'
        / 'site-packages/nvidia/cu13/include')
    options = [f'--gpu-architecture=sm_{arch[0]}{arch[1]}'.encode(),
               b'--std=c++17', b'--use_fast_math',
               b'--device-as-default-execution-space',
               f'--include-path={include}'.encode()]
    digest = hashlib.sha256(source + repr((options, check(nvrtc.nvrtcVersion()))).encode()).hexdigest()[:24]
    cache = Path.home() / '.cache/video-lod/bf16'
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / (digest + '.cubin')
    if path.is_file():
        cubin = path.read_bytes()
    else:
        program = check(nvrtc.nvrtcCreateProgram(source, b'bf16_prepare.cu', 0, [], []))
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
    functions = {name: check(cuda.cuModuleGetFunction(module, name.encode()))
                 for name in _KERNELS}
    _modules[device] = (module, functions)
    return _modules[device]


def launch(name, grid, args, *, threads=128):
    from cuda.bindings import driver as cuda

    values = [ctypes.c_void_p(x.data_ptr()) if isinstance(x, torch.Tensor) else
              x if isinstance(x, ctypes._SimpleCData) else ctypes.c_int(x)
              for x in args]
    pointers = (ctypes.c_void_p * len(values))(*[ctypes.addressof(x) for x in values])
    check(cuda.cuLaunchKernel(_module()[1][name], *grid,
        threads, 1, 1, 0, cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        ctypes.addressof(pointers), 0))
