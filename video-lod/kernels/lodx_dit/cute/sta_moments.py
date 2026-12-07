"""CuTe value variance and scale statistics for quantized H3 pages."""
import cutlass
import cutlass.cute as cute
import cutlass.utils

class ValueVarianceAndMax:
    """Original shifted variance plus per-channel V maxima in one read."""
    def __init__(self,prefix):self.prefix=prefix

    @cute.jit
    def __call__(self,v,index,out,maxima,stream):
        self.kernel(v,index,out,maxima).launch(
            grid=(maxima.shape[2],v.shape[0]*v.shape[1],1),block=(128,1,1),stream=stream)

    @cute.kernel
    def kernel(self,v,index,out,maxima):
        d,_,_=cute.arch.thread_idx()
        page,bh,_=cute.arch.block_idx()
        b,h=bh//v.shape[1],bh%v.shape[1]
        maximum=cutlass.Float32(0)
        if page<out.shape[2]:
            shared=cutlass.utils.SmemAllocator().allocate_tensor(cutlass.Float32,cute.make_layout(4))
            base,dv,vv=cutlass.Float32(0),cutlass.Float32(0),cutlass.Float32(0)
            count=cutlass.Int32(0)
            for row in range(64):
                ix=index[page*64+row]
                if ix>=0:
                    z=v[b,h,ix,d].to(cutlass.Float32)
                    maximum=cute.arch.fmax(maximum,cute.math.abs(z))
                    if count==0:base=z
                    delta=z-base
                    dv+=delta;vv+=delta*delta;count+=1
            n=cute.arch.fmax(count.to(cutlass.Float32),1.)
            var=cute.arch.fmax(vv/n-(dv/n)*(dv/n),0.)
            for shift in cutlass.range_constexpr(5):
                var+=cute.arch.shuffle_sync_bfly(var,offset=1<<shift,mask=-1,mask_and_clamp=31)
            if d%32==0:shared[d//32]=var
            cute.arch.sync_threads()
            if d==0:out[b,h,page]=shared[0]+shared[1]+shared[2]+shared[3]
        else:
            for row in range(64):
                ix=(page-out.shape[2])*64+row
                if ix<self.prefix:
                    z=v[b,h,ix,d].to(cutlass.Float32)
                    maximum=cute.arch.fmax(maximum,cute.math.abs(z))
        maxima[b,h,page,d]=maximum
