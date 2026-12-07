/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
// Adapted from ComfyKitchen's sol_attn_vtranspose.cu at
// e9ea99cf2f0af1d0c49c04690d4153a91c2b8668.
#pragma once

// Retains its page-sized shared-memory staging and 4x4 byte register transpose
// into contiguous key-axis stores. Indexed token gathering and FP8/INT8 packing
// are Video LoD adaptations; this is not a verbatim copy of the upstream kernel.
template<int TT> __device__ void pack_v_impl(const __nv_bfloat16* v,const float* vs,const int* index,
    unsigned char* vt,int T,int H,long long vb,long long vh,long long vn,int audio_pages
) {
    constexpr int SLD=144;
    __shared__ __align__(16) unsigned char tile[TT*SLD];
    __shared__ float sc[256];
    int bh=blockIdx.y,t0=blockIdx.x*TT;
    sc[threadIdx.x]=vs[(bh*5+1+threadIdx.x/128)*128+threadIdx.x%128];
    __syncthreads();
    const __nv_bfloat16* src=v+(bh/H)*vb+(bh%H)*vh;
    for(int i=threadIdx.x;i<TT*8;i+=256){
        int row=i/8,d=(i%8)*16,ix=t0+row<T?index[t0+row]:-1;
        uint4 packed=make_uint4(0,0,0,0);
        if(ix>=0){
            const int scale_offset=128*(t0+row>=audio_pages*64);
            uint4 a=*reinterpret_cast<const uint4*>(src+(long long)ix*vn+d);
            uint4 b=*reinterpret_cast<const uint4*>(src+(long long)ix*vn+d+8);
            __nv_bfloat16* halves[2]={reinterpret_cast<__nv_bfloat16*>(&a),reinterpret_cast<__nv_bfloat16*>(&b)};
            unsigned int* words=reinterpret_cast<unsigned int*>(&packed);
            #pragma unroll
            for(int j=0;j<4;j++){
                float z[4];
                #pragma unroll
                for(int c=0;c<4;c++)z[c]=__fdiv_rn(__bfloat162float(halves[j/2][(j%2)*4+c]),sc[scale_offset+d+j*4+c]);
                words[j]=pack4(z[0],z[1],z[2],z[3]);
            }
        }
        int r=row%64,pr=(row/64)*64+(r/32)*32+8*((r%16)/4)+4*((r%32)/16)+r%4;
        *reinterpret_cast<uint4*>(tile+pr*SLD+d)=packed;
    }
    __syncthreads();
    unsigned char* dst=vt+(long long)bh*128*T+t0;
    for(int idx=threadIdx.x;idx<32*(TT/4);idx+=256){
        int cg=idx/(TT/4),tg=(idx%(TT/4))*4;
        if(t0+tg>=T)continue;
        unsigned int r[4];
        #pragma unroll
        for(int j=0;j<4;j++)r[j]=*reinterpret_cast<const unsigned int*>(tile+(tg+j)*SLD+cg*4);
        #pragma unroll
        for(int i=0;i<4;i++){
            unsigned int w=((r[0]>>(i*8))&255)|(((r[1]>>(i*8))&255)<<8)
                |(((r[2]>>(i*8))&255)<<16)|(((r[3]>>(i*8))&255)<<24);
            *reinterpret_cast<unsigned int*>(dst+(long long)(cg*4+i)*T+tg)=w;
        }
    }
}

// A page-sized transpose uses less shared memory and permits six CTAs/SM.
extern "C" __global__ void pack_v_quantized(
    const __nv_bfloat16* v,const float* vs,const int* index,unsigned char* vt,
    int T,int H,long long vb,long long vh,long long vn,int audio_pages){
    pack_v_impl<256>(v,vs,index,vt,T,H,vb,vh,vn,audio_pages);
}
