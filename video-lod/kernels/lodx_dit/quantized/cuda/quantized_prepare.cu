// Direct BF16 to scaled FP8/INT8 preparation for the quantized LoD reader.
// No FP32 copies of whole QKV tensors; all running attention stays FP32.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#ifndef PREP_INT8
#define PREP_INT8 0
#endif
constexpr float QK_RANGE = PREP_INT8 ? 127.f : 8.f;

__device__ int inv_d(int p) {
    int r=p&31; return (p&~31)+16*((r>>2)&1)+4*(r>>3)+(r&3);
}
__device__ int inv_k(int p) {
    int r=p&15; return (p&~15)+4*((r&7)/2)+2*(r/8)+(r&1);
}
__device__ float warp_max(float x) {
    for(int n=16;n;n>>=1)x=fmaxf(x,__shfl_xor_sync(0xffffffff,x,n));
    return x;
}
// Query-independent log mass lost to cancellation in each pooled K page.
// One read of BF16 K; no full-resolution FP32 allocation.
__device__ unsigned int pack4(float a,float b,float c,float d) {
#if PREP_INT8
    int ia=__float2int_rn(a),ib=__float2int_rn(b),ic=__float2int_rn(c),id=__float2int_rn(d);
    unsigned int out,hi;
    asm("cvt.pack.sat.s8.s32.b32 %0, %1, %2, 0;":"=r"(hi):"r"(id),"r"(ic));
    asm("cvt.pack.sat.s8.s32.b32 %0, %1, %2, %3;":"=r"(out):"r"(ib),"r"(ia),"r"(hi));
    return out;
#else
    unsigned short lo,hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;":"=h"(lo):"f"(b),"f"(a));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;":"=h"(hi):"f"(d),"f"(c));
    return (unsigned int)lo|((unsigned int)hi<<16);
#endif
}
// Fit the scale to the already-quantized codes: argmin_s ||x-s*c||^2.
// Codes remain bounded by8, so FP16 tile products retain their overflow bound.
// No second quantization, input reread, or change to BF16 routing statistics.
#ifndef FIT_QK_SCALE
#define FIT_QK_SCALE 0
#endif
__device__ unsigned int quantize_qk4(const float (&x)[4],float& scale) {
    unsigned int word=pack4(__fdiv_rn(x[0],scale),__fdiv_rn(x[1],scale),__fdiv_rn(x[2],scale),__fdiv_rn(x[3],scale));
#if FIT_QK_SCALE && !PREP_INT8
    float2 lo=__half22float2(__nv_cvt_fp8x2_to_halfraw2((unsigned short)word,__NV_E4M3));
    float2 hi=__half22float2(__nv_cvt_fp8x2_to_halfraw2((unsigned short)(word>>16),__NV_E4M3));
    float numerator=(x[0]*lo.x+x[1]*lo.y)+(x[2]*hi.x+x[3]*hi.y);
    float denominator=(lo.x*lo.x+lo.y*lo.y)+(hi.x*hi.x+hi.y*hi.y);
    for(int delta=16;delta;delta>>=1){
        numerator+=__shfl_xor_sync(0xffffffff,numerator,delta);
        denominator+=__shfl_xor_sync(0xffffffff,denominator,delta);
    }
    if(denominator>0.f)scale=__fdiv_rn(numerator,denominator);
#endif
    return word;
}
constexpr int LD=136;
template<int THREADS=128> __device__ void stage64(__nv_bfloat16* tile,const __nv_bfloat16* x,const int* index,int pg,long long sn) {
    for(int i=threadIdx.x;i<64*16;i+=THREADS){
        int row=i/16,d=(i%16)*8,ix=index[pg*64+row];
        uint4 value=make_uint4(0,0,0,0);
        if(ix>=0)value=*reinterpret_cast<const uint4*>(x+(long long)ix*sn+d);
        *reinterpret_cast<uint4*>(tile+row*LD+d)=value;
    }
}
#include "vtranspose.cuh"

// Gather indexed pages in 16-byte chunks, then pack rows for the quantized reader.
__device__ void pack_qk_impl(const __nv_bfloat16* x,const int* index,
    unsigned char* out,float* scale,int T,int H,int is_k,long long sb,long long sh,long long sn) {
    __shared__ __align__(16) __nv_bfloat16 tile[64*LD];
    int pg=blockIdx.x,bh=blockIdx.y;
    stage64(tile,x+(bh/H)*sb+(bh%H)*sh,index,pg,sn);__syncthreads();
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    for(int row=warp;row<64;row+=4){
        int r=pg*64+row,sr=is_k?inv_k(row):row,d=inv_d(lane*4);
        uint2 bits=*reinterpret_cast<const uint2*>(tile+sr*LD+d);
        const __nv_bfloat16* val=reinterpret_cast<const __nv_bfloat16*>(&bits);
        float z[4],m=0;
        #pragma unroll
        for(int j=0;j<4;j++){
            z[j]=__bfloat162float(val[j]);
            m=fmaxf(m,fabsf(z[j]));
        }
        float s=fmaxf(warp_max(m)/QK_RANGE,1e-8f);
        unsigned int packed=quantize_qk4(z,s);
        long long dst=is_k?((long long)bh*T+r)*128:(((long long)(bh/H)*T+r)*H+bh%H)*128;
        *reinterpret_cast<unsigned int*>(out+dst+lane*4)=packed;
        if(lane==0){
            if(is_k){scale[((long long)bh*T+r)*2]=s;scale[((long long)bh*T+r)*2+1]=index[pg*64+sr]>=0?0.f:-3e38f;}
            else scale[((long long)(bh/H)*T+r)*H+bh%H]=s;
        }
    }
}

#define QP_ARGS const __nv_bfloat16* x,const int* index,unsigned char* out,float* scale,int T,int H,int is_k,long long sb,long long sh,long long sn
#define QP_PASS x,index,out,scale,T,H,is_k,sb,sh,sn
extern "C" __global__ void pack_qk_quantized(QP_ARGS){pack_qk_impl(QP_PASS);}

#undef QP_ARGS
#undef QP_PASS
