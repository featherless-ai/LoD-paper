"""Fused exact plus coarse FP8/INT8 reader for Video LoD."""

import ctypes
import math

import torch

from ..cuda_utils import check


class LodPort:
    """The quantized packer constructs this reader directly."""

    def __call__(self, *, output):
        from cuda.bindings import driver as cuda

        shape = (self.b, self.n, self.h, 128)
        out = output
        if out.shape != shape or out.dtype != torch.bfloat16 or not out.is_contiguous():
            raise ValueError('Expected contiguous token-major BF16 output')
        pointers = [x.data_ptr() for x in self.buffers] + [self.text_ids.data_ptr()]
        values = [ctypes.c_void_p(x) for x in pointers]
        values += [ctypes.c_void_p(out.data_ptr())]
        values += [ctypes.c_int(x) for x in
                   (self.t, self.tp, self.h, self.ntb, self.tail_group)]
        values += [ctypes.c_float(128**-.5 * math.log2(math.e)),
                   ctypes.c_void_p(self.qindex.data_ptr()),
                   ctypes.c_int(self.n)]
        values += [ctypes.c_void_p(x.data_ptr()) for x in self.coarse_buffers]
        values += [ctypes.c_int(self.coarse_buffers[0].shape[2]),
                   ctypes.c_int(self.coarse_buffers[3].shape[-1]),
                   ctypes.c_int(self.audio_pages), ctypes.c_int(self.prefix)]
        args = (ctypes.c_void_p * len(values))(*[ctypes.addressof(x) for x in values])
        full_groups = self.tp // 64 if self.coarse_module['text'] is not None else self.g
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        check(cuda.cuLaunchKernel(self.coarse_module['full'], full_groups, self.b * self.h, 1,
            128, 1, 1, 0, stream, ctypes.addressof(args), 0))
        if self.coarse_module['text'] is not None and self.g > full_groups:
            check(cuda.cuLaunchKernel(self.coarse_module['text'], self.g - full_groups,
                self.b * self.h, 1,
                128, 1, 1, 0, stream, ctypes.addressof(args), 0))
