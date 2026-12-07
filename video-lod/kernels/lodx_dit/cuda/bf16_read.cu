// Compact singleton/full BF16 LoD. Q64/KV64, per-query coarse scores,
// one FP32 online softmax, direct counted page lists and output scatter.
#include <cuda_runtime.h>
#include <cuda_bf16.h>

__device__ __forceinline__ int sw(int r,int d){return r*128+(d^((r&7)*8));}
__device__ __forceinline__ void copy16(__nv_bfloat16* s,const __nv_bfloat16* g){
    unsigned a=__cvta_generic_to_shared(s);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(a),"l"(g));
}
__device__ __forceinline__ void ld4(unsigned* r,const __nv_bfloat16* s){
    unsigned addr=__cvta_generic_to_shared(s);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];":"=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]):"r"(addr));
}
__device__ __forceinline__ void ld4t(unsigned* r,const __nv_bfloat16* s){
    unsigned addr=__cvta_generic_to_shared(s);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];":"=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]):"r"(addr));
}
__device__ __forceinline__ void mma(float* c,const unsigned* a,unsigned b0,unsigned b1){
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        :"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
}
__device__ __forceinline__ unsigned pack(float a,float b){
    __nv_bfloat162 x=__floats2bfloat162_rn(a,b);return *reinterpret_cast<unsigned*>(&x);
}
extern "C" __global__ void __launch_bounds__(128,3) bf16_read(
    const __nv_bfloat16* q,const __nv_bfloat16* k,const __nv_bfloat16* v,
    const __nv_bfloat16* ck,const __nv_bfloat16* cv,const float2* cs,
    const unsigned short* ids,const int* counts,const int* coarse,
    const unsigned short* text_ids,
    const int* qi,const int* valid,__nv_bfloat16* out,
    int T,int TP,int H,int G,int P,int page_count,int tail_group,
    int R,int C,int output_n,long long qb,long long qh,long long qn){
    __shared__ __align__(16) __nv_bfloat16 sk[64*128],sv[64*128];
    __shared__ float bias[64];
    int group=blockIdx.x,bh=blockIdx.y,tid=threadIdx.x,lane=tid%32,warp=tid/32;
    int g=lane/4,d=lane%4,b=bh/H,h=bh%H;
    unsigned qa[8][4];
    #pragma unroll
    for(int kc=0;kc<8;kc++){
        int row0=group*64+warp*16+g,row1=row0+8;
        int ix0=qi[row0],ix1=qi[row1];
        const __nv_bfloat16* q0=q+(long long)b*qb+(long long)h*qh
            +(long long)max(ix0,0)*qn+kc*16+d*2;
        const __nv_bfloat16* q1=q+(long long)b*qb+(long long)h*qh
            +(long long)max(ix1,0)*qn+kc*16+d*2;
        qa[kc][0]=ix0>=0?*reinterpret_cast<const unsigned*>(q0):0;
        qa[kc][1]=ix1>=0?*reinterpret_cast<const unsigned*>(q1):0;
        qa[kc][2]=ix0>=0?*reinterpret_cast<const unsigned*>(q0+8):0;
        qa[kc][3]=ix1>=0?*reinterpret_cast<const unsigned*>(q1+8):0;
    }
    float acc[16][4]={};float m[2]={-3e38f,-3e38f},sum[2]={0.f,0.f};
    long long row=(long long)bh*G+group;
    const unsigned short* row_ids=(group>=page_count || group==tail_group)
        ?text_ids:ids+row*P;
    int nf=counts[row],nc=coarse[row*C],tiles=nf+(nc+63)/64;
    for(int tile=0;tile<tiles;tile++){
        if(tile<nf){
            int page=row_ids[tile];
            for(int i=tid;i<64*16;i+=128){
                int r=i/16,c=(i%16)*8;
                long long src=((long long)bh*TP+page*64+r)*128+c;
                copy16(sk+sw(r,c),k+src);copy16(sv+sw(r,c),v+src);
            }
            if(tid<64)bias[tid]=tid<valid[page]?0.f:-3e38f;
        }else{
            int start=(tile-nf)*64;
            for(int i=tid;i<64*16;i+=128){
                int r=i/16,c=(i%16)*8,pos=start+r;
                int index=pos<nc?coarse[row*C+pos+1]:0;
                long long src=((long long)bh*R+index)*128+c;
                copy16(sk+sw(r,c),ck+src);copy16(sv+sw(r,c),cv+src);
            }
            if(tid<64){int pos=start+tid;int ix=pos<nc?coarse[row*C+pos+1]:0;
                bias[tid]=pos<nc?cs[(long long)bh*R+ix].y:-3e38f;}
        }
        asm volatile("cp.async.commit_group;");asm volatile("cp.async.wait_group 0;");__syncthreads();
        float scores[8][4]={};
        #pragma unroll
        for(int kc=0;kc<8;kc++){
            #pragma unroll
            for(int nt=0;nt<8;nt+=2){
                unsigned kb[4];ld4(kb,sk+sw(nt*8+lane%8+(lane/16)*8,kc*16+((lane/8)%2)*8));
                mma(scores[nt],qa[kc],kb[0],kb[1]);mma(scores[nt+1],qa[kc],kb[2],kb[3]);
            }
        }
        float mx[2]={m[0],m[1]};
        #pragma unroll
        for(int nt=0;nt<8;nt++){
            float b0=bias[nt*8+d*2],b1=bias[nt*8+d*2+1];
            #pragma unroll
            for(int e=0;e<4;e++){
                scores[nt][e]=scores[nt][e]*0.12751743082459868f+(e%2?b1:b0);
                mx[e/2]=fmaxf(mx[e/2],scores[nt][e]);
            }
        }
        #pragma unroll
        for(int r=0;r<2;r++){
            mx[r]=fmaxf(mx[r],__shfl_xor_sync(0xffffffff,mx[r],1));
            mx[r]=fmaxf(mx[r],__shfl_xor_sync(0xffffffff,mx[r],2));
            float scale=exp2f(m[r]-mx[r]);sum[r]*=scale;m[r]=mx[r];
            #pragma unroll
            for(int nt=0;nt<16;nt++){acc[nt][r*2]*=scale;acc[nt][r*2+1]*=scale;}
        }
        float ps[2]={0.f,0.f};
        #pragma unroll
        for(int nt=0;nt<8;nt++){
            #pragma unroll
            for(int e=0;e<4;e++){scores[nt][e]=exp2f(scores[nt][e]-m[e/2]);ps[e/2]+=scores[nt][e];}
        }
        #pragma unroll
        for(int r=0;r<2;r++){
            ps[r]+=__shfl_xor_sync(0xffffffff,ps[r],1);ps[r]+=__shfl_xor_sync(0xffffffff,ps[r],2);sum[r]+=ps[r];
        }
        #pragma unroll
        for(int kc=0;kc<4;kc++){
            unsigned pa[4]={pack(scores[kc*2][0],scores[kc*2][1]),pack(scores[kc*2][2],scores[kc*2][3]),
                pack(scores[kc*2+1][0],scores[kc*2+1][1]),pack(scores[kc*2+1][2],scores[kc*2+1][3])};
            #pragma unroll
            for(int nt=0;nt<16;nt+=2){
                unsigned vb[4];ld4t(vb,sv+sw(kc*16+lane%16,nt*8+(lane/16)*8));
                mma(acc[nt],pa,vb[0],vb[1]);mma(acc[nt+1],pa,vb[2],vb[3]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for(int r=0;r<2;r++){
        int orig=qi[group*64+warp*16+g+r*8];
        if(orig>=0){
            long long dst=((long long)b*output_n+orig)*H+h;
            #pragma unroll
            for(int nt=0;nt<16;nt++){
                unsigned val=pack(acc[nt][r*2]/sum[r],acc[nt][r*2+1]/sum[r]);
                *reinterpret_cast<unsigned*>(out+dst*128+nt*8+d*2)=val;
            }
        }
    }
}
