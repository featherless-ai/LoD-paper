"""CUDA BF16 Q64/KV64 reader using compact routed page lists."""
import ctypes,hashlib,sys
from pathlib import Path
import torch
from .cuda_utils import check as _check
_modules={}

def module():
    from cuda.bindings import driver as cuda,nvrtc
    device=torch.cuda.current_device()
    if device in _modules:return _modules[device]
    torch.cuda.current_stream()
    arch=torch.cuda.get_device_capability()
    source=Path(__file__).with_name('cuda').joinpath('bf16_read.cu').read_bytes()
    include=Path(sys.prefix)/'lib'/f'python{sys.version_info.major}.{sys.version_info.minor}'/'site-packages/nvidia/cu13/include'
    options=[f'--gpu-architecture=sm_{arch[0]}{arch[1]}'.encode(),b'--std=c++17',b'--use_fast_math',b'--device-as-default-execution-space',f'--include-path={include}'.encode()]
    digest=hashlib.sha256(source+repr((options,_check(nvrtc.nvrtcVersion()))).encode()).hexdigest()[:24]
    cache=Path.home()/'.cache/video-lod/bf16';cache.mkdir(parents=True,exist_ok=True);path=cache/(digest+'.cubin')
    if path.is_file():cubin=path.read_bytes()
    else:
        prog=_check(nvrtc.nvrtcCreateProgram(source,b'bf16_read.cu',0,[],[]))
        try:
            status=nvrtc.nvrtcCompileProgram(prog,len(options),options)
            log=b' '*_check(nvrtc.nvrtcGetProgramLogSize(prog));_check(nvrtc.nvrtcGetProgramLog(prog,log))
            if int(status[0]):raise RuntimeError(log.decode(errors='replace'))
            cubin=b' '*_check(nvrtc.nvrtcGetCUBINSize(prog));_check(nvrtc.nvrtcGetCUBIN(prog,cubin));path.write_bytes(cubin)
        finally:_check(nvrtc.nvrtcDestroyProgram(prog))
    mod=_check(cuda.cuModuleLoadData(cubin));fn=_check(cuda.cuModuleGetFunction(mod,b'bf16_read'))
    _modules[device]=dict(module=mod,full=fn);return _modules[device]


def read(reader, output):
    from cuda.bindings import driver as cuda
    q,k,v=reader.q,reader.k,reader.v;sta=reader.geometry.sta
    b,h,n,_=q.shape;t=sta.buckets[0].query_index.numel();p=sta.page_counts.numel();g=t//64
    out=output
    if out.shape!=(b,n,h,128) or out.dtype!=torch.bfloat16 or not out.is_contiguous():raise ValueError('Expected matching contiguous BTHD BF16 output')
    tensors=(q,k,v,*reader.bank,*reader.routes,reader.text_ids,
             sta.buckets[0].query_index,sta.page_counts,out)
    args=[ctypes.c_void_p(x.data_ptr()) for x in tensors]
    args += [ctypes.c_int(x) for x in (t,k.shape[2],h,g,reader.routes[0].shape[-1],p,
             sta.audio_pages-1,reader.bank[0].shape[2],reader.routes[2].shape[-1],n)]
    args += [ctypes.c_longlong(x) for x in q.stride()[:3]]
    ptrs=(ctypes.c_void_p*len(args))(*[ctypes.addressof(x) for x in args])
    _check(cuda.cuLaunchKernel(module()['full'],g,b*h,1,128,1,1,0,cuda.CUstream(torch.cuda.current_stream().cuda_stream),ctypes.addressof(ptrs),0))
