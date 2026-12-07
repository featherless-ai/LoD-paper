"""CuTe gather for the 64-token H3 video and audio pages."""

import cutlass
import cutlass.cute as cute


class GatherRows:
    @cute.jit
    def __call__(self, src: cute.Tensor, index: cute.Tensor,
                 out: cute.Tensor, stream):
        self.kernel(src, index, out).launch(
            grid=(cute.ceil_div(out.shape[2] * out.shape[3], 1024),
                  out.shape[0] * out.shape[1], 1),
            block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, src: cute.Tensor, index: cute.Tensor,
               out: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        block, bh, _ = cute.arch.block_idx()
        vec = block * 128 + tid
        row, col = vec // (out.shape[3] // 8), (vec % (out.shape[3] // 8)) * 8
        b, h = bh // out.shape[1], bh % out.shape[1]
        if row < out.shape[2]:
            ix = index[row]
            value = cute.make_rmem_tensor((8,), src.element_type)
            value.fill(0)
            atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(),
                                       src.element_type, num_bits_per_copy=128)
            if ix >= 0:
                source = cute.local_tile(src[b, h, ix, None], (8,), (col // 8,))
                cute.copy(atom, source, value)
            target = cute.local_tile(out[b, h, row, None], (8,), (col // 8,))
            cute.copy(atom, value, target)
