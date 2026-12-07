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

// Modified from ComfyKitchen's MMA arithmetic for the Video LoD FP8/INT8 reader.
#pragma once
#include "layout.cuh"
#include <cuda_fp8.h>
namespace comfy_numeric {
using namespace comfy_layout;
#if !PORT_FP8
using dot_t = int32_t;
using comfy_layout::tile_qk;
using comfy_layout::tile_scores;
#else
using dot_t = float;
__device__ __forceinline__ uint32_t pack_f8(float a,float b,float c,float d){
    uint16_t lo,hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;":"=h"(lo):"f"(b),"f"(a));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;":"=h"(hi):"f"(d),"f"(c));
    return uint32_t(lo)|(uint32_t(hi)<<16);
}
__device__ __forceinline__ void mma_f8h(uint32_t* c,const uint32_t* a,const uint32_t* b){
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
        :"+r"(c[0]),"+r"(c[1]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));
}

__device__ __forceinline__ void tile_qk(const int8_t* sK_tile, const uint32_t (&qa)[TILE_KC][4],
                                        int g, int qd, float (&s_acc)[TILE_NKT][4]) {
    #pragma unroll
    for (int nt = 0; nt < TILE_NKT; ++nt) {
        s_acc[nt][0] = 0; s_acc[nt][1] = 0; s_acc[nt][2] = 0; s_acc[nt][3] = 0;
        uint32_t half_acc[2] = {0,0};
        const int R = nt * 8 + g;
        const int8_t* krow = sK_tile + R * TILE_LDK + ((qd & 1) << 3);
        const int swk = swz_k(R), qhi = qd >> 1;
        #pragma unroll
        for (int kc = 0; kc < TILE_KC; ++kc) {
            const uint2 kb = *reinterpret_cast<const uint2*>(krow + (((kc * 2 + qhi) ^ swk) << 4));
            uint32_t kbf[2] = {kb.x, kb.y};
            mma_f8h(half_acc, qa[kc], kbf);
        }
        const __half* halves=reinterpret_cast<const __half*>(half_acc);
        #pragma unroll
        for(int e=0;e<4;++e)s_acc[nt][e]=__half2float(halves[e]);
    }
}

// Scores in log2 units: (int dot) * qsc[row] * ks + bias, with the tile's 64
// (ks, bias) pairs at kb_src. The row max is folded into the same loop.
__device__ __forceinline__ void tile_scores(const float (&s_acc)[TILE_NKT][4], const float2* kb_src,
                                            const float (&qsc)[2], int qd, float (&p_val)[TILE_NKT][4],
                                            float (&bmax)[2]) {
    #pragma unroll
    for (int nt = 0; nt < TILE_NKT; ++nt) {
        const int c0 = nt * 8 + qd * 2;
        const float4 kb4 = *reinterpret_cast<const float4*>(kb_src + c0);
        const float k0s = kb4.x, m0 = kb4.y, k1s = kb4.z, m1 = kb4.w;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int row = e >> 1;
            const float s = (e & 1) ? fmaf((float)s_acc[nt][e], qsc[row] * k1s, m1)
                                    : fmaf((float)s_acc[nt][e], qsc[row] * k0s, m0);
            p_val[nt][e] = s;
            bmax[row] = fmaxf(bmax[row], s);
        }
    }
}

#endif  // PORT_FP8 QK arithmetic

// Online softmax over the tile's scores (<= TILE_MASKED masked) and O += P.V.
// P is u8 against the block max bmax; l sums the packed bytes so numerator and
// denominator quantize identically. (l_r, c_r) is the row state, c_r the
// scale of o_acc and l_r. The reader only visits tiles with live keys.
template <bool ROW_VALUE=false>
__device__ __forceinline__ void tile_softmax_pv(float (&p_val)[TILE_NKT][4], float (&bmax)[2],
                                                const int8_t* sVt_tile, int g, int qd,
                                                float (&m_r)[2], float (&l_r)[2], float (&c_r)[2],
                                                float (&o_acc)[TILE_NT][4]) {
    #pragma unroll
    for (int off = 1; off <= 2; off <<= 1) {
        bmax[0] = fmaxf(bmax[0], __shfl_xor_sync(0xffffffffu, bmax[0], off));
        bmax[1] = fmaxf(bmax[1], __shfl_xor_sync(0xffffffffu, bmax[1], off));
    }
    const float alpha0 = exp2f(c_r[0] - bmax[0]);
    const float alpha1 = exp2f(c_r[1] - bmax[1]);
    c_r[0] = bmax[0]; c_r[1] = bmax[1];
    m_r[0] = fmaxf(m_r[0], bmax[0]);
    m_r[1] = fmaxf(m_r[1], bmax[1]);
    // u8 P scale folded into the exponent (+log2 255); l carries it too
    const float m_off[2] = {bmax[0] - 7.99435344f,
                            bmax[1] - 7.99435344f};
    #pragma unroll
    for (int nt = 0; nt < TILE_NKT; ++nt) {
        #pragma unroll
        for (int e = 0; e < 4; ++e)
            p_val[nt][e] = exp2f(p_val[nt][e] - m_off[e >> 1]);
    }

#if PORT_FP8
#define PACK_PROB pack_f8
#else
#define PACK_PROB comfy_layout::pack_u8x4
#endif
    // free repack (see the header comment): n-tiles (4kk, 4kk+1) -> keys 32kk+4q..+3
    uint32_t pa[TILE_PKC][4];
    #pragma unroll
    for (int kk = 0; kk < TILE_PKC; ++kk) {
        const int b0 = 4 * kk, b1 = b0 + 1, b2 = b0 + 2, b3 = b0 + 3;
        pa[kk][0] = PACK_PROB(p_val[b0][0], p_val[b0][1], p_val[b1][0], p_val[b1][1]);
        pa[kk][1] = PACK_PROB(p_val[b0][2], p_val[b0][3], p_val[b1][2], p_val[b1][3]);
        pa[kk][2] = PACK_PROB(p_val[b2][0], p_val[b2][1], p_val[b3][0], p_val[b3][1]);
        pa[kk][3] = PACK_PROB(p_val[b2][2], p_val[b2][3], p_val[b3][2], p_val[b3][3]);
    }
#undef PACK_PROB
#if !PORT_FP8
    uint32_t li[2] = {0, 0};
    #pragma unroll
    for (int kk = 0; kk < TILE_PKC; ++kk) {
        li[0] = __dp4a(pa[kk][0], 0x01010101u, li[0]);
        li[0] = __dp4a(pa[kk][2], 0x01010101u, li[0]);
        li[1] = __dp4a(pa[kk][1], 0x01010101u, li[1]);
        li[1] = __dp4a(pa[kk][3], 0x01010101u, li[1]);
    }
#else
    float li[2] = {0, 0};
    #pragma unroll
    for(int nt=0;nt<TILE_NKT;++nt){
        li[0] += p_val[nt][0] + p_val[nt][1];
        li[1] += p_val[nt][2] + p_val[nt][3];
    }
#endif  // PORT_FP8 probability sum
    #pragma unroll
    for (int off = 1; off <= 2; off <<= 1) {
        li[0] += __shfl_xor_sync(0xffffffffu, li[0], off);
        li[1] += __shfl_xor_sync(0xffffffffu, li[1], off);
    }
    l_r[0] = l_r[0] * alpha0 + (float)li[0];
    l_r[1] = l_r[1] * alpha1 + (float)li[1];
    const float out_alpha0=alpha0,out_alpha1=alpha1;


#if COARSE_LDMATRIX
    if constexpr(ROW_VALUE) {
        const int lane=(g<<2)+qd;
        #pragma unroll
        for(int nt=0;nt<TILE_NT;nt+=2) {
#if !PORT_FP8
            int32_t acc0[4]={0,0,0,0},acc1[4]={0,0,0,0};
#else
            uint32_t acc0[2]={0,0},acc1[2]={0,0};
#endif
            #pragma unroll
            for(int kk=0;kk<TILE_PKC;++kk) {
                const int row=kk*32+lane;
                const int col16=nt/2;
                const uint32_t addr=(uint32_t)__cvta_generic_to_shared(sVt_tile+row*128+((col16^swz_k(row))<<4));
                uint32_t r0,r1,r2,r3;
                asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];"
                    :"=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3):"r"(addr));
                const uint32_t v0[2]={r0,r2},v1[2]={r1,r3};
#if !PORT_FP8
                mma_u8s8(acc0,pa[kk],v0);mma_u8s8(acc1,pa[kk],v1);
#else
                mma_f8h(acc0,pa[kk],v0);mma_f8h(acc1,pa[kk],v1);
#endif
            }
            #pragma unroll
            for(int e=0;e<4;++e) {
#if PORT_FP8
                const float a=__half2float(reinterpret_cast<const __half*>(acc0)[e]);
                const float b=__half2float(reinterpret_cast<const __half*>(acc1)[e]);
#else
                const float a=acc0[e],b=acc1[e];
#endif
                const float alpha=e<2?out_alpha0:out_alpha1;
                const float va=a,vb=b;
                o_acc[nt][e]=fmaf(o_acc[nt][e],alpha,va);
                o_acc[nt+1][e]=fmaf(o_acc[nt+1][e],alpha,vb);
            }
        }
    } else
#endif
    {
    #pragma unroll
    for (int nt = 0; nt < TILE_NT; ++nt) {
        dot_t d[4] = {0, 0, 0, 0};
#if PORT_FP8
        uint32_t half_acc[2] = {0,0};
#endif
        const int C = nt * 8 + g;
        const int8_t* vcol = sVt_tile + C * TILE_LDV + ((qd & 1) << 3);
        const int swv = swz_v(C), qhi2 = qd >> 1;
        #pragma unroll
        for (int kk = 0; kk < TILE_PKC; ++kk) {
            const uint2 vb = *reinterpret_cast<const uint2*>(vcol + (((kk * 2 + qhi2) ^ swv) << 4));
            uint32_t vbf[2] = {vb.x, vb.y};
            #if !PORT_FP8
            mma_u8s8(d, pa[kk], vbf);
#else
            mma_f8h(half_acc, pa[kk], vbf);
#endif
        }
#if PORT_FP8
        const __half* halves=reinterpret_cast<const __half*>(half_acc);
        #pragma unroll
        for(int e=0;e<4;++e)d[e]=__half2float(halves[e]);
#endif
        o_acc[nt][0] = fmaf(o_acc[nt][0], out_alpha0, (float)d[0]);
        o_acc[nt][1] = fmaf(o_acc[nt][1], out_alpha0, (float)d[1]);
        o_acc[nt][2] = fmaf(o_acc[nt][2], out_alpha1, (float)d[2]);
        o_acc[nt][3] = fmaf(o_acc[nt][3], out_alpha1, (float)d[3]);
    }
    }
}


}
