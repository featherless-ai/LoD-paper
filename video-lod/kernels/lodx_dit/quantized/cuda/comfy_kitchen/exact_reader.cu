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

// Modified from ComfyKitchen Sol-Attn for Video LoD: each query block reads
// its routed exact pages and coarse representatives in one online softmax.
//
// INT8 or FP8 MMA. The PV A operand wants 4 consecutive keys per lane where the
// score C layout gives 2; comfy_layout::perm_key (applied to K and its
// scales) makes the repack free: score n-tiles (4kk, 4kk+1) hold lane q's
// logical keys 32kk+4q..+3. sK and the K scales are indexed by PHYSICAL slot,
// sVt by LOGICAL key. K scales/bias are read straight from global ((ks, bias)
// of an adjacent column pair is one aligned 16 B load). Inputs are padded to
// Tp so the cp.async copies run unconditionally. The V scale and the 1/255 P
// scale are constant across key blocks and fold into the epilogue.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

#include "layout.cuh"
#include "numeric.cuh"
#include "coarse_tile.cuh"

#ifndef TEXT_QUERY
#define TEXT_QUERY -1
#endif

// Based on comfy-kitchen v0.2.33, e9ea99cf2f0af1d0c49c04690d4153a91c2b8668.
using TOut = __nv_bfloat16;
using namespace comfy_layout;

constexpr int HD = HEAD_DIM, BQ = BLOCK, BK = BLOCK;
constexpr int NWARP = BQ / 16, NTHREADS = NWARP * 32;
constexpr int KC = TILE_KC, NKT = TILE_NKT, NT = TILE_NT;   // tile shapes: layout.cuh
constexpr int LDK = TILE_LDK, LDV = TILE_LDV;               // 128 B / 64 B rows, XOR-swizzled
constexpr int NSTAGE = 2;      // pipeline depth; occupancy beats depth here

// qi:  [B,T,H,D] int8
// qs:  [B,T,H] f32
// kiP: [B*H,Tp,D] int8 (perm_key + perm_d)   ksb: [B*H,Tp] float2 = (ks, bias)
// vTi: [B*H,D,Tp] int8 (transposed; perm_d on keys, no perm_key)   vsc: [B*H,D] f32
// sm_120 fits 3 blocks/SM without spilling; sm_89 would spill, so Ada is unbounded.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#ifndef READER_MIN_CTAS
#define READER_MIN_CTAS 3
#endif
#define SOL_EXACT_BOUNDS __launch_bounds__(NTHREADS, READER_MIN_CTAS)
#else
#define SOL_EXACT_BOUNDS __launch_bounds__(NTHREADS)
#endif

extern "C" __global__ void SOL_EXACT_BOUNDS quantized_lod_read(
    const int8_t* __restrict__ qi, const float* __restrict__ qs,
    const int8_t* __restrict__ kiP, const float2* __restrict__ ksb,
    const int8_t* __restrict__ vTi, const float* __restrict__ vsc,
    const uint16_t* __restrict__ blk_idx, const int32_t* __restrict__ blk_cnt,
    const uint16_t* __restrict__ text_ids,
    TOut* __restrict__ out,
    int T, int Tp, int H, int NTB, int tail_group, float scale_log2,
    const int32_t* __restrict__ query_index,int output_n,
    const int8_t* __restrict__ coarse_k,const int8_t* __restrict__ coarse_v,
    const float2* __restrict__ coarse_scales,const int32_t* __restrict__ coarse_ids,
    int coarse_n,int coarse_stride,int audio_pages,int prefix
)
{
#if SOL_SM80
    __shared__ __align__(16) int8_t sK[NSTAGE * BK * LDK];
    __shared__ __align__(16) int8_t sVt[NSTAGE * HD * LDV];
#define SK(b)   (sK   + (size_t)(b) * BK * LDK)
#define SVT(b)  (sVt  + (size_t)(b) * HD * LDV)

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, qd = lane & 3;
    const int bh = blockIdx.y;
    const int q_block=blockIdx.x+(TEXT_QUERY==1 ? Tp/BK : 0),q_groups=T/BQ;
    const int batch = bh / H, head = bh % H;
    const int64_t bh_base = (int64_t)batch * T * H * HD + (int64_t)head * HD;
    const int64_t bh_s    = (int64_t)batch * T * H + head;
    const int64_t vT_base = (int64_t)bh * HD * Tp;
    const int64_t vsc_base = (int64_t)bh * HD * 5;
    const int64_t kp_base = (int64_t)bh * Tp;   // pre-permuted K is [B*H, Tp, D]
    const int64_t kd_base = (int64_t)bh * Tp * HD;

    const int q_row0 = q_block * BQ + warp * 16 + g;

    uint32_t qa[KC][4];
    float qsc[2];
    {
        const int r0 = min(q_row0, T - 1), r1 = min(q_row0 + 8, T - 1);
        const int8_t* p0 = qi + bh_base + (int64_t)r0 * H * HD;
        const int8_t* p1 = qi + bh_base + (int64_t)r1 * H * HD;
        #pragma unroll
        for (int kc = 0; kc < KC; ++kc) {
            const int c0 = kc * 32 + qd * 8;      // perm_d put a0 and a2 side by side
            const uint2 a0 = *reinterpret_cast<const uint2*>(p0 + c0);
            const uint2 a1 = *reinterpret_cast<const uint2*>(p1 + c0);
            qa[kc][0] = a0.x; qa[kc][2] = a0.y;
            qa[kc][1] = a1.x; qa[kc][3] = a1.y;
        }
        qsc[0] = qs[bh_s + (int64_t)r0 * H] * scale_log2;
        qsc[1] = qs[bh_s + (int64_t)r1 * H] * scale_log2;
    }

#if TEXT_QUERY == 1
    const uint16_t* my_idx = text_ids;
#elif TEXT_QUERY == 0
    const uint16_t* my_idx = q_block==tail_group ? text_ids
        : blk_idx + (int64_t)(bh * q_groups + q_block) * NTB;
#else
    const uint16_t* my_idx = (q_block>=Tp/BK || q_block==tail_group) ? text_ids
        : blk_idx + (int64_t)(bh * q_groups + q_block) * NTB;
#endif
    const int n_blocks=blk_cnt[bh * q_groups + q_block];

    // resume route's state: one (o, m, l) per (b, h, query block)
    float o_acc[NT][4];
    float m_r[2], l_r[2], c_r[2];
    #pragma unroll
    for(int nt=0;nt<NT;++nt) {
        #pragma unroll
        for(int e=0;e<4;++e)o_acc[nt][e]=0.f;
    }
    m_r[0]=m_r[1]=c_r[0]=c_r[1]=-__int_as_float(0x7f800000);
    l_r[0]=l_r[1]=0.f;

    int value_group=0;
    auto change_value_group = [&](int next) {
        if(next!=value_group) {
            #pragma unroll
            for(int nt=0;nt<NT;nt++) {
                const int c=nt*8+qd*2;
                const float r0=vsc[vsc_base+value_group*HD+c]/vsc[vsc_base+next*HD+c];
                const float r1=vsc[vsc_base+value_group*HD+c+1]/vsc[vsc_base+next*HD+c+1];
                o_acc[nt][0]*=r0;o_acc[nt][2]*=r0;
                o_acc[nt][1]*=r1;o_acc[nt][3]*=r1;
            }
            value_group=next;
        }
    };

#define SOLX_STAGE(kbi, buf)                                               \
    {                                                                      \
        const int64_t k0_ = (int64_t)(kbi) * BK;   /* kbi is a block id */ \
        constexpr int VEC = HD / 16;                                       \
        for (int idx = tid; idx < BK * VEC; idx += NTHREADS) {             \
            const int p = idx / VEC, c16 = idx % VEC;                      \
            cp_async16(SK(buf) + p * LDK + ((c16 ^ swz_k(p)) << 4),        \
                       kiP + kd_base + (k0_ + p) * HD + c16 * 16);         \
        }                                                                  \
        for (int idx = tid; idx < HD * 4; idx += NTHREADS) {               \
            const int c = idx >> 2, part = idx & 3;                        \
            cp_async16(SVT(buf) + c * LDV + ((part ^ swz_v(c)) << 4),      \
                       vTi + vT_base + (int64_t)c * Tp + k0_ + part * 16); \
        }                                                                  \
    }


    #pragma unroll
    for (int st = 0; st < NSTAGE - 1; ++st) {
        if (st < n_blocks) {
            SOLX_STAGE(my_idx[st], st);
        }
        cp_commit();
    }

    auto compute_tile = [&](int cur, const float2* kb_src) {
        comfy_numeric::dot_t s_acc[NKT][4];
        comfy_numeric::tile_qk(SK(cur), qa, g, qd, s_acc);
        float p_val[NKT][4];
        float bmax[2] = {m_r[0] - 20.f, m_r[1] - 20.f};   // floor: 2^-20 under the running max
        comfy_numeric::tile_scores(s_acc, kb_src, qsc, qd, p_val, bmax);
        comfy_numeric::tile_softmax_pv<>(p_val, bmax, SVT(cur), g, qd, m_r, l_r, c_r, o_acc);
    };

    for (int kb = 0; kb < n_blocks; ++kb) {
        const int cur = kb % NSTAGE;
        const int64_t cur_k0 = (int64_t)my_idx[kb] * BK;
        const int ahead = kb + NSTAGE - 1;
        if (ahead < n_blocks) {
            SOLX_STAGE(my_idx[ahead], ahead % NSTAGE);
        }
        cp_commit();
        cp_wait<NSTAGE - 1>();
        __syncthreads();


        change_value_group(my_idx[kb]<audio_pages?1:2);
        compute_tile(cur, ksb + kp_base + cur_k0);
        __syncthreads();   // next iteration refills `cur`
    }
#undef SOLX_STAGE

    // Video LoD coarse representative pass is implemented outside the adapted reader.
#include "coarse_read.inc"

    // l is zero only when a row got no mass from either branch; zeros are right there
    const float inv0 = 1.f / fmaxf(l_r[0], 1e-30f);
    const float inv1 = 1.f / fmaxf(l_r[1], 1e-30f);
    #pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int r = q_row0 + rr * 8;
        if (r >= T) continue;
        const float inv = rr ? inv1 : inv0;
        const int original_row=query_index[r];
        if(original_row<0)continue;
        const int64_t output_row=((int64_t)batch*output_n+original_row)*H+head;
        TOut* orow=out+output_row*HD;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int c = nt * 8 + qd * 2;
            float v0=o_acc[nt][rr*2]*inv*vsc[vsc_base+value_group*HD+c];
            float v1=o_acc[nt][rr*2+1]*inv*vsc[vsc_base+value_group*HD+c+1];
            orow[c]=from_f32<TOut>(v0);
            orow[c+1]=from_f32<TOut>(v1);
        }
    }
#endif  // SOL_SM80
}
