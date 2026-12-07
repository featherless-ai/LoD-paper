// SPDX-License-Identifier: Apache-2.0
// Gather 64 independently selected representatives into the quantized reader layout.
#pragma once
#include "layout.cuh"

__device__ __forceinline__ void stage_coarse(
    int8_t* sk,int8_t* sv,
    const int8_t* keys,const int8_t* values,
    const int32_t* ids,int start,int count) {
    using namespace comfy_layout;
    const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
#if COARSE_PREFETCH
    // One ID lookup/predicate supplies both K and V for a logical row.
    #pragma unroll
    for(int idx=tid;idx<64*8;idx+=128){
        const int row=idx/8,c16=idx%8,pos=start+row,kr=perm_key_inv(row);
        int8_t* kd=sk+kr*128+((c16^swz_k(kr))<<4);
        int8_t* vd=sv+row*128+((c16^swz_k(row))<<4);
        if(pos<count){
            const int64_t offset=(int64_t)ids[pos]*128+c16*16;
            cp_async16(kd,keys+offset);cp_async16(vd,values+offset);
        }else{
            *reinterpret_cast<uint4*>(kd)=make_uint4(0,0,0,0);
            *reinterpret_cast<uint4*>(vd)=make_uint4(0,0,0,0);
        }
    }
#else
    // K rows already have perm_d on channels. Relabel keys so the score
    // fragments can become PV operands without a shared probability tile.
    #pragma unroll
    for(int idx=tid;idx<64*8;idx+=128) {
        const int row=idx/8,c16=idx%8,pos=start+perm_key(row);
        int8_t* dst=sk+row*128+((c16^swz_k(row))<<4);
        if(pos<count)cp_async16(dst,keys+(int64_t)ids[pos]*128+c16*16);
        else *reinterpret_cast<uint4*>(dst)=make_uint4(0,0,0,0);
    }
#if COARSE_LDMATRIX
    // Stage row-major V asynchronously too. Blackwell's 8-bit matrix load
    // will transpose directly into MMA fragments, without a staging transpose.
    #pragma unroll
    for(int idx=tid;idx<64*8;idx+=128) {
        const int row=idx/8,c16=idx%8,pos=start+row;
        int8_t* dst=sv+row*128+((c16^swz_k(row))<<4);
        if(pos<count)cp_async16(dst,values+(int64_t)ids[pos]*128+c16*16);
        else *reinterpret_cast<uint4*>(dst)=make_uint4(0,0,0,0);
    }
#else
    // A warp loads four complete rows, 16 contiguous bytes per lane.
    // Four lanes exchange words and transpose 4x4 bytes in registers.
    // This avoids 16 scattered byte stores per 16-byte source vector.
    #pragma unroll
    for(int first=0;first<64;first+=16) {
        const int row=first+warp*4+(lane>>3),c16=(lane&7)*16;
        const int pos=start+row;
        uint4 raw=make_uint4(0,0,0,0);
        if(pos<count)raw=*reinterpret_cast<const uint4*>(values+(int64_t)ids[pos]*128+c16);
        const uint32_t words[4]={raw.x,raw.y,raw.z,raw.w};
        const int selector=(lane>>3)|(((lane>>3)+4)<<4);
        const int keycol=perm_d(first+warp*4);
        #pragma unroll
        for(int i=0;i<4;++i) {
            const uint32_t w=words[i];
            const uint32_t w0=__shfl_sync(0xffffffffu,w,(lane&7));
            const uint32_t w1=__shfl_sync(0xffffffffu,w,(lane&7)+8);
            const uint32_t w2=__shfl_sync(0xffffffffu,w,(lane&7)+16);
            const uint32_t w3=__shfl_sync(0xffffffffu,w,(lane&7)+24);
            const uint32_t packed=__byte_perm(__byte_perm(w0,w1,selector),__byte_perm(w2,w3,selector),0x5410);
            const int col=c16+i*4+(lane>>3);
            const int offset=col*64+(((keycol>>4)^swz_v(col))<<4)+(keycol&15);
            *reinterpret_cast<uint32_t*>(sv+offset)=packed;
        }
    }
#endif
#endif
}
