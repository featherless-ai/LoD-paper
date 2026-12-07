#include <cuda_runtime.h>

extern "C" __global__ void page_route_score(
    const float* dots,const float* query_ratio,const float* key_mass,
    const float2* score,const float* variance,float* priority,
    int G,int P,int prefix){
    int item=blockIdx.x*blockDim.x+threadIdx.x,bh=blockIdx.y;
    if(item<G*P){
        int group=item/P,page=item%P;
        float corrected=dots[(long long)bh*G*P+item]
            *query_ratio[(long long)bh*G+group]
            *expf(key_mass[(long long)bh*P+page]);
        // Preserve the historical two-kernel rounding order. Small changes
        // here can reorder cutoff ties in the fixed-budget allocator.
        volatile float raw=corrected+
            score[((long long)bh*(prefix+P))+prefix+page].y
            *7.842065147748377f;
        priority[(long long)bh*G*P+item]=raw*0.19127614623689798f
            +log2f(fmaxf(variance[(long long)bh*P+page],1.17549435e-38f));
    }
}

// Convert an already computed priority matrix to the same compact decision
// mask. A warp handles one consecutive group of 32 pages, preserving the
// historical BMM + score arithmetic used by the quality-tested path.
extern "C" __global__ void page_route_priority_mask(
    const float* priority,const float* cutoff,unsigned* masks,
    int G,int P,int words){
    int lane=threadIdx.x&31,warp=threadIdx.x>>5,bh=blockIdx.y;
    int item=blockIdx.x*4+warp;
    if(item>=G*words)return;
    int group=item/words,word=item-group*words,page=word*32+lane;
    bool selected=page<P&&priority[((long long)bh*G+group)*P+page]>cutoff[bh];
    unsigned mask=__ballot_sync(0xffffffff,selected);
    if(lane==0)masks[((long long)bh*G+group)*words+word]=mask;
}

extern "C" __global__ void page_route_allocate(
    const float* priority,
    const int* local_ids,const int* local_counts,const int2* cross_bounds,
    const int* populations,
    unsigned short* exact_ids,int* exact_counts,int* coarse,
    int G,int P,int audio,int prefix,int sort_width,
    int local_width,int exact_width,int coarse_width,int allowance){
    extern __shared__ unsigned char shared[];
    unsigned char* exact=shared;
    float* sorted=reinterpret_cast<float*>(shared+((P+3)&~3));
    unsigned short* sorted_ids=reinterpret_cast<unsigned short*>(sorted+sort_width);
    int group=blockIdx.x,bh=blockIdx.y,tid=threadIdx.x;
    long long row=(long long)bh*G+group;
    unsigned short* row_ids=exact_ids+row*exact_width;
    int* row_coarse=coarse+row*coarse_width;
    if(group>=P){
        for(int i=tid;i<prefix;i+=blockDim.x)row_coarse[1+i]=i;
        if(tid==0){exact_counts[row]=P;row_coarse[0]=prefix;}
        return;
    }
    for(int i=tid;i<P;i+=blockDim.x)exact[i]=0;
    __syncthreads();
    int local_count=local_counts[group];
    int2 cross=cross_bounds[group];
    int cross_count=cross.y-cross.x;
    for(int i=tid;i<local_count;i+=blockDim.x){
        int page=local_ids[(long long)group*local_width+i];
        exact[page]=1;
    }
    for(int i=tid;i<cross_count;i+=blockDim.x)exact[cross.x+i]=1;
    for(int i=tid;i<prefix;i+=blockDim.x)row_coarse[1+i]=i;
    __syncthreads();
    for(int i=tid;i<sort_width;i+=blockDim.x){
        sorted[i]=(i<P&&!exact[i])?
            priority[((long long)bh*G+group)*P+i]:-3e38f;
        sorted_ids[i]=i<P?(unsigned short)i:(unsigned short)65535;
    }
    __syncthreads();
    for(int width=2;width<=sort_width;width<<=1){
        for(int stride=width>>1;stride;stride>>=1){
            for(int i=tid;i<sort_width;i+=blockDim.x){
                int other=i^stride;
                if(other>i){
                    bool descending=(i&width)==0;
                    float a=sorted[i],b=sorted[other];
                    if((descending&&a<b)||(!descending&&a>b)){
                        sorted[i]=b;sorted[other]=a;
                        unsigned short id=sorted_ids[i];
                        sorted_ids[i]=sorted_ids[other];sorted_ids[other]=id;
                    }
                }
            }
            __syncthreads();
        }
    }
    if(tid==0){
        int spent=0;
        for(int rank=0;rank<P;rank++){
            int page=sorted_ids[rank];
            if(page>=P||exact[page])continue;
            // Coarse coverage is unconditional. Every centroid-to-page
            // promotion costs 63 optional slots, including the ragged tail.
            int delta=63;
            if(spent+delta>allowance)continue;
            spent+=delta;exact[page]=1;
        }
        int full=0,coarse_count=0;
        for(int page=0;page<P;page++)if(exact[page])
            row_ids[full++]=(unsigned short)page;
        for(int page=0;page<P;page++)if(!exact[page])
            row_coarse[1+prefix+coarse_count++]=prefix+page;
        exact_counts[row]=full;
        row_coarse[0]=prefix+coarse_count;
    }
}

// Compact the threshold bitset into the exact and coarse page lists consumed
// by the readers, adding all mandatory routes regardless of their score.
extern "C" __global__ void page_route_threshold_mask(
    const unsigned* masks,
    const int* local_ids,const int* local_counts,const int2* cross_bounds,
    unsigned short* exact_ids,int* exact_counts,int* coarse,
    int G,int P,int prefix,int words,int local_width,
    int exact_width,int coarse_width){
    extern __shared__ unsigned char exact[];
    int group=blockIdx.x,bh=blockIdx.y,tid=threadIdx.x;
    int lane=tid&31,warp=tid>>5;
    int* scan=reinterpret_cast<int*>(exact+((P+3)&~3));
    long long row=(long long)bh*G+group;
    unsigned short* row_ids=exact_ids+row*exact_width;
    int* row_coarse=coarse+row*coarse_width;
    if(group>=P){
        for(int i=tid;i<prefix;i+=blockDim.x)row_coarse[1+i]=i;
        if(tid==0){exact_counts[row]=P;row_coarse[0]=prefix;}
        return;
    }
    for(int page=tid;page<P;page+=blockDim.x)
        exact[page]=(masks[row*words+page/32]>>(page&31))&1;
    __syncthreads();
    int local_count=local_counts[group];
    int2 cross=cross_bounds[group];
    for(int i=tid;i<local_count;i+=blockDim.x){
        int page=local_ids[(long long)group*local_width+i];
        exact[page]=1;
    }
    for(int i=tid;i<cross.y-cross.x;i+=blockDim.x)
        exact[cross.x+i]=1;
    for(int i=tid;i<prefix;i+=blockDim.x)row_coarse[1+i]=i;
    __syncthreads();
    if(tid<10)scan[tid]=0;
    __syncthreads();
    for(int start=0;start<P;start+=blockDim.x){
        int page=start+tid;
        bool full=page<P&&exact[page];
        bool closed=page<P&&!full;
        unsigned full_mask=__ballot_sync(0xffffffff,full);
        unsigned closed_mask=__ballot_sync(0xffffffff,closed);
        if(lane==0){
            scan[warp]=__popc(full_mask);
            scan[4+warp]=__popc(closed_mask);
        }
        __syncthreads();
        unsigned before=lane?((1u<<lane)-1):0;
        int full_rank=scan[8]+__popc(full_mask&before);
        int closed_rank=scan[9]+__popc(closed_mask&before);
        #pragma unroll
        for(int prior=0;prior<4;prior++)if(prior<warp){
            full_rank+=scan[prior];
            closed_rank+=scan[4+prior];
        }
        if(full)row_ids[full_rank]=(unsigned short)page;
        if(closed)row_coarse[1+prefix+closed_rank]=prefix+page;
        __syncthreads();
        if(tid==0){
            scan[8]+=scan[0]+scan[1]+scan[2]+scan[3];
            scan[9]+=scan[4]+scan[5]+scan[6]+scan[7];
        }
        __syncthreads();
    }
    if(tid==0){
        exact_counts[row]=scan[8];
        row_coarse[0]=prefix+scan[9];
    }
}

// Optional reproduction diagnostic: accumulate the exact valid-token pair
// equivalents read by every routed layer. It is deliberately a separate
// kernel so production timing is unchanged unless --measure-pairs is used.
extern "C" __global__ void page_route_count_pairs(
    const unsigned short* ids,const int* counts,const int* coarse,
    const int* populations,unsigned long long* totals,
    int G,int P,int prefix,int exact_width,int coarse_width,int av_tokens){
    __shared__ unsigned long long sums[128];
    int group=blockIdx.x,bh=blockIdx.y,tid=threadIdx.x;
    long long row=(long long)bh*G+group;
    unsigned long long keys=0;
    int count=counts[row];
    for(int i=tid;i<count;i+=blockDim.x)
        keys+=(unsigned long long)populations[ids[row*exact_width+i]];
    sums[tid]=keys;
    __syncthreads();
    for(int stride=blockDim.x/2;stride;stride>>=1){
        if(tid<stride)sums[tid]+=sums[tid+stride];
        __syncthreads();
    }
    if(tid==0){
        unsigned long long queries=populations[group];
        atomicAdd(totals+bh*4,queries*sums[0]);
        atomicAdd(totals+bh*4+1,queries*(coarse[row*coarse_width]-prefix));
        if(group==0){
            unsigned long long tokens=(unsigned long long)prefix+av_tokens;
            atomicAdd(totals+bh*4+2,
                (unsigned long long)prefix*(tokens+av_tokens));
            atomicAdd(totals+bh*4+3,tokens*tokens);
        }
    }
}
