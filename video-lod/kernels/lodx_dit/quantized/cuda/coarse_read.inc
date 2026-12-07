// Video LoD coarse representative pass within the quantized reader.
    cp_wait<0>();
    __syncthreads();
    const int32_t* all_selected=coarse_ids+(int64_t)(bh*q_groups+q_block)*coarse_stride;
    int left=min(prefix,all_selected[0]),right=all_selected[0];
    while(left<right) {
        const int mid=(left+right)/2;
        if(all_selected[1+mid]<prefix+audio_pages)left=mid+1;else right=mid;
    }
    const int audio_end=left;
    for(int segment=0;segment<3;segment++) {
        const int begin=segment==0?0:segment==1?min(prefix,all_selected[0]):audio_end;
        const int end=segment==0?min(prefix,all_selected[0]):segment==1?audio_end:all_selected[0];
        if(begin==end)continue;
        change_value_group(segment==0?0:segment+2);
        const int32_t* selected=all_selected+begin;
        const int coarse_count=end-begin;
    const int coarse_tiles=(coarse_count+63)/64;
    const int64_t coarse_base=(int64_t)bh*coarse_n;
    auto load_coarse = [&](int tile,int buf) {
        stage_coarse(SK(buf),SVT(buf),
            coarse_k+coarse_base*128,coarse_v+coarse_base*128,
            selected+1,tile*64,coarse_count);
    };
    if(coarse_tiles>0)load_coarse(0,0);
    cp_commit();
    for(int tile=0;tile<coarse_tiles;++tile) {
        const int cur=tile%2;
        if(tile+1<coarse_tiles)load_coarse(tile+1,(tile+1)%2);
        cp_commit();
        cp_wait<1>();
        __syncthreads();
#if COARSE_PREFETCH
        // Load each scale/bias pair once per warp, then broadcast it to
        // score fragments. No extra shared memory or occupancy reduction.
        const int scale_pos=tile*64+lane*2;
        const float2 lane_s0=scale_pos<coarse_count ? coarse_scales[coarse_base+selected[1+scale_pos]] : make_float2(0.f,NEG);
        const float2 lane_s1=scale_pos+1<coarse_count ? coarse_scales[coarse_base+selected[2+scale_pos]] : make_float2(0.f,NEG);
#endif
        comfy_numeric::dot_t scores[NKT][4];
        comfy_numeric::tile_qk(SK(cur),qa,g,qd,scores);
        float p_val[NKT][4];
        float bmax[2]={m_r[0]-20.f,m_r[1]-20.f};
        #pragma unroll
        for(int nt=0;nt<NKT;++nt) {
#if COARSE_PREFETCH
            const int source_lane=perm_key(nt*8+qd*2)/2;
            const float2 s0=make_float2(__shfl_sync(0xffffffffu,lane_s0.x,source_lane),__shfl_sync(0xffffffffu,lane_s0.y,source_lane));
            const float2 s1=make_float2(__shfl_sync(0xffffffffu,lane_s1.x,source_lane),__shfl_sync(0xffffffffu,lane_s1.y,source_lane));

#else
            const int pos=tile*64+perm_key(nt*8+qd*2);
            const float2 s0=pos<coarse_count ? coarse_scales[coarse_base+selected[1+pos]] : make_float2(0.f,NEG);
            const float2 s1=pos+1<coarse_count ? coarse_scales[coarse_base+selected[2+pos]] : make_float2(0.f,NEG);
#endif
            #pragma unroll
            for(int e=0;e<4;++e) {
                const int row=e>>1;
                const float value=e&1 ? fmaf(scores[nt][e],qsc[row]*s1.x,s1.y) : fmaf(scores[nt][e],qsc[row]*s0.x,s0.y);
                p_val[nt][e]=value;bmax[row]=fmaxf(bmax[row],value);
            }
        }
        comfy_numeric::tile_softmax_pv<(COARSE_LDMATRIX!=0)>(p_val,bmax,SVT(cur),g,qd,m_r,l_r,c_r,o_acc);
        __syncthreads();
    }
    cp_wait<0>();
    __syncthreads();
    }
