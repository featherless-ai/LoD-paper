// BF16 preparation for the Video LoD reader. All page operands remain BF16.
#include <cuda_runtime.h>
#include <cuda_bf16.h>

constexpr int PAGE = 64;
constexpr int DIM = 128;
constexpr int SHARED_STRIDE = 136;

__device__ __forceinline__ int feature_slot(int channel) {
    int low = channel & 31;
    return (channel & ~31) + 16 * ((low >> 2) & 1) + 4 * (low >> 3) + (low & 3);
}

__device__ __forceinline__ int key_slot(int row) {
    int low = row & 15;
    return (row & ~15) + 4 * ((low & 7) / 2) + 2 * (low / 8) + (low & 1);
}

__device__ __forceinline__ void gather_page(
    __nv_bfloat16* tile, const __nv_bfloat16* source,
    const int* index, int page, long long token_stride) {
    for (int item = threadIdx.x; item < PAGE * 16; item += blockDim.x) {
        int row = item / 16;
        int channel = (item % 16) * 8;
        int token = index[page * PAGE + row];
        uint4 data = make_uint4(0, 0, 0, 0);
        if (token >= 0)
            data = *reinterpret_cast<const uint4*>(source + (long long)token * token_stride + channel);
        *reinterpret_cast<uint4*>(tile + row * SHARED_STRIDE + channel) = data;
    }
}

// Compute one BF16 query mean and cancellation ratio for each 64-query block.
// The reader addresses the original Q tensor through the same page index, so
// this pass no longer writes a second full copy of Q.
extern "C" __global__ void pack_q_root_bf16(
    const __nv_bfloat16* q, const int* index, int T, int H,
    long long batch_stride, long long head_stride, long long token_stride,
    __nv_bfloat16* query_mean, int group_count, float* query_ratio) {
    __shared__ __align__(16) __nv_bfloat16 tile[PAGE * SHARED_STRIDE];
    __shared__ float lengths[8];
    int page = blockIdx.x;
    int bh = blockIdx.y;
    const __nv_bfloat16* source = q + (bh / H) * batch_stride + (bh % H) * head_stride;
    gather_page(tile, source, index, page, token_stride);
    __syncthreads();

    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;
    int channel = feature_slot(lane * 4);
    float length_sum = 0.f;
    for (int row = warp; row < PAGE; row += 4) {
        uint2 bits = *reinterpret_cast<const uint2*>(tile + row * SHARED_STRIDE + channel);
        const __nv_bfloat16* value = reinterpret_cast<const __nv_bfloat16*>(&bits);
        float norm = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float x = __bfloat162float(value[j]);
            norm += x * x;
        }
        for (int offset = 16; offset; offset >>= 1)
            norm += __shfl_xor_sync(0xffffffff, norm, offset);
        length_sum += sqrtf(norm);
    }
    if (lane == 0) lengths[warp] = length_sum;
    __syncthreads();

    int channel_mean = threadIdx.x;
    float total = 0.f;
    int count = 0;
    for (int row = 0; row < PAGE; ++row) {
        if (index[page * PAGE + row] >= 0) {
            total += __bfloat162float(tile[row * SHARED_STRIDE + channel_mean]);
            ++count;
        }
    }
    __nv_bfloat16 mean = __float2bfloat16_rn(__fdiv_rn(total, fmaxf(float(count), 1.f)));
    query_mean[((long long)bh * group_count + page) * DIM + channel_mean] = mean;
    float norm = __bfloat162float(mean);
    norm *= norm;
    for (int offset = 16; offset; offset >>= 1)
        norm += __shfl_xor_sync(0xffffffff, norm, offset);
    if (lane == 0) lengths[warp + 4] = norm;
    __syncthreads();
    if (threadIdx.x == 0) {
        float average = ((lengths[0] + lengths[1]) + (lengths[2] + lengths[3]))
                        / float(max(count, 1));
        float pooled = sqrtf((lengths[4] + lengths[5]) + (lengths[6] + lengths[7]));
        query_ratio[(long long)bh * (T / PAGE) + page] = average / fmaxf(pooled, 1e-12f);
    }
    if (page == T / PAGE - 1)
        for (int group = T / PAGE; group < group_count; ++group)
            query_mean[((long long)bh * group_count + group) * DIM + channel_mean] = __float2bfloat16_rn(0.f);
}

// Build only the BF16 root centroid used by the release route. The same
// staged K tile also feeds the exact-key packer and the cancellation correction.
extern "C" __global__ void build_root_bf16(
    const __nv_bfloat16* k,const __nv_bfloat16* v,const int* index,
    const float* pop,unsigned char* ck,unsigned char* cv,
    float2* cs,int P,int A,int prefix,int H,
    long long kb,long long kh,long long kn,long long vb,long long vh,long long vn,
    unsigned char* packed_k,unsigned char* packed_v,float* variance,
    float* log_mass) {
    __shared__ __align__(16) __nv_bfloat16 mean_k[SHARED_STRIDE];
    __shared__ __align__(16) __nv_bfloat16 full_k[64*SHARED_STRIDE];
    __shared__ __align__(16) __nv_bfloat16 full_v[64*SHARED_STRIDE];
    __shared__ float warp_lengths[4],warp_variance[4],mean_length;
    int page=blockIdx.x,bh=blockIdx.y,d=threadIdx.x;
    const __nv_bfloat16* keys=k+(bh/H)*kb+(bh%H)*kh;
    const __nv_bfloat16* vals=v+(bh/H)*vb+(bh%H)*vh;
    gather_page(full_k,keys,index,page,kn);
    gather_page(full_v,vals,index,page,vn);
    __syncthreads();
    const auto load_key=[&](int row){return __bfloat162float(full_k[row*SHARED_STRIDE+d]);};
    const auto load_value=[&](int row){return __bfloat162float(full_v[row*SHARED_STRIDE+d]);};
    const long long bank_row=(long long)bh*(prefix+P)+prefix+page;
    float root_key,root_value;
    int population=__float2int_rn(exp2f(pop[page]));
    if(page<A||population<64){
        float x=0,y=0;int count=0;
        for(int r=0;r<64;r++){
            int ix=index[page*64+r];
            if(ix>=0){
                x+=load_key(r);
                y+=load_value(r);
                count++;
            }
        }
        float n=fmaxf(float(count),1.f);
        root_key=__fdiv_rn(x,n);root_value=__fdiv_rn(y,n);
    }else{
        float rk[32],rv[32];
        #pragma unroll
        for(int s=0;s<32;s++){
            int slot=(s/16)*32+s%16;
            rk[s]=.5f*(load_key(slot)+load_key(slot+16));
            rv[s]=.5f*(load_value(slot)+load_value(slot+16));
        }
        #pragma unroll
        for(int depth=0;depth<5;depth++){
            int nodes=16>>depth;
            #pragma unroll
            for(int s=0;s<nodes;s++){
                int lo=2*s,hi=2*s+1;
                if(depth==0){lo=s;hi=s+16;}
                else if(depth==2){lo=(s/2)*4+s%2;hi=lo+2;}
                rk[s]=.5f*(rk[lo]+rk[hi]);rv[s]=.5f*(rv[lo]+rv[hi]);
            }
        }
        root_key=rk[0];root_value=rv[0];
    }
    __nv_bfloat16 rounded_key=__float2bfloat16_rn(root_key);
    mean_k[d]=rounded_key;
    reinterpret_cast<__nv_bfloat16*>(cv)[bank_row*128+d]
        =__float2bfloat16_rn(root_value);
    __syncthreads();

    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    float base=0.f,dv=0.f,vv=0.f;int value_count=0;
    for(int row=0;row<64;row++)if(index[page*64+row]>=0){
        float value=load_value(row);
        if(value_count==0)base=value;
        float delta=value-base;
        dv+=delta;vv+=delta*delta;value_count++;
    }
    float value_n=fmaxf(float(value_count),1.f);
    float value_variance=fmaxf(vv/value_n-(dv/value_n)*(dv/value_n),0.f);
    for(int delta=16;delta;delta>>=1)
        value_variance+=__shfl_xor_sync(0xffffffff,value_variance,delta);
    if(lane==0)warp_variance[warp]=value_variance;
    if(warp==0){
        int kd=feature_slot(lane*4);float x[4],norm=0;
        #pragma unroll
        for(int j=0;j<4;j++){
            x[j]=__bfloat162float(mean_k[kd+j]);norm+=x[j]*x[j];
        }
        for(int delta=16;delta;delta>>=1)norm+=__shfl_xor_sync(0xffffffff,norm,delta);
        if(lane==0)mean_length=sqrtf(norm);
        *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(ck)
            +bank_row*128+kd)=*reinterpret_cast<const uint2*>(mean_k+kd);
        if(lane==0)cs[bank_row]=make_float2(1.f,pop[page]);
    }

    float page_length_sum=0;
    for(int row=warp;row<64;row+=4){
        int sr=key_slot(row),kd=feature_slot(lane*4);
        uint2 bits=*reinterpret_cast<const uint2*>(full_k+sr*SHARED_STRIDE+kd);
        uint2 value_bits=*reinterpret_cast<const uint2*>(full_v+sr*SHARED_STRIDE+kd);
        const __nv_bfloat16* val=reinterpret_cast<const __nv_bfloat16*>(&bits);
        float x[4],norm=0;
        #pragma unroll
        for(int j=0;j<4;j++){
            x[j]=__bfloat162float(val[j]);
            norm+=x[j]*x[j];
        }
        for(int delta=16;delta;delta>>=1)norm+=__shfl_xor_sync(0xffffffff,norm,delta);
        page_length_sum+=sqrtf(norm);
        long long natural=(long long)bh*P*64+page*64+sr;
        *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(packed_k)
            +natural*128+kd)=bits;
        *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(packed_v)
            +natural*128+kd)=value_bits;
    }
    if(lane==0)warp_lengths[warp]=page_length_sum;
    __syncthreads();
    if(threadIdx.x==0){
        float total=(warp_lengths[0]+warp_lengths[1])+(warp_lengths[2]+warp_lengths[3]);
        int count=population;
        float correction=logf(fmaxf(total/float(max(count,1)),1e-12f)
                              /fmaxf(mean_length,1e-12f));
        log_mass[(long long)bh*P+page]=correction;
        cs[bank_row].y+=correction*1.4426950408889634f;
        variance[(long long)bh*P+page]=
            (warp_variance[0]+warp_variance[1])+
            (warp_variance[2]+warp_variance[3]);
    }
}

// Exact conditioning keys/values in the compact BF16 bank. Routing does not
// score text rows; every query reads these individual rows unconditionally.
extern "C" __global__ void pack_text_bf16(const __nv_bfloat16* k,const __nv_bfloat16* v,
    __nv_bfloat16* ck,__nv_bfloat16* cv,float2* cs,
    int P,int prefix,int H,long long kb,long long kh,long long kn,long long vb,long long vh,long long vn) {
    int row=blockIdx.x*8+threadIdx.x/16,d=(threadIdx.x%16)*8,bh=blockIdx.y;
    if(row>=prefix)return;
    long long out=((long long)bh*(prefix+P)+row)*128+d;
    uint4 kk=*reinterpret_cast<const uint4*>(k+(bh/H)*kb+(bh%H)*kh+(long long)row*kn+d);
    uint4 vv=*reinterpret_cast<const uint4*>(v+(bh/H)*vb+(bh%H)*vh+(long long)row*vn+d);
    *reinterpret_cast<uint4*>(ck+out)=kk;*reinterpret_cast<uint4*>(cv+out)=vv;
    if(d==0)cs[(long long)bh*(prefix+P)+row]=make_float2(1.f,0.f);
}
