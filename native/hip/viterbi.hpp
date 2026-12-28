#pragma once

// HIP adaptation of shaders/trellis_viterbi.comp. The cost of extension
// c depends only on the last ten bits of the previous state. One lane
// prices four predecessors for four extensions and records 8 bits per step.
namespace vit {
constexpr U lanes=256;
constexpr U states=1024;
constexpr bool circular=TRELLIS_VITERBI==2;

__device__ inline U parent(U low, U record) {
    return (low>>2) | (((record>>(2*(low&3)))&3)<<8);
}

__global__ void solve(const float* target,const float* diagonal,const float* table,
                      Trial* trials,U rows,U n
#if TRELLIS_REFINE
                      ,const Trial* seeds=nullptr
#endif
                      ) {
    const U t=threadIdx.x, row=blockIdx.x;
    const U trial=blockIdx.y, expert=blockIdx.z;
    const U index=(expert*scale_trials+trial)*rows+row;
    target+=expert*rows*64;
    diagonal+=expert*n;
    __shared__ float costs[2][states], x[64], d[64], scale, energy;
    __shared__ unsigned char history[64][lanes];
    __shared__ U pin;
    __shared__ unsigned long long winner;
    if (t<64) {
        x[t]=target[t*rows+row];
        d[t]=diagonal[t];
    }
    __syncthreads();
    if (t==0) {
        float e=0;
        #pragma unroll
        for (U j=0;j<64;++j) e=fmaf(x[j],x[j],e);
        energy=e;
        scale=sqrtf(e/64.f)*scale_seed(trial);
#if TRELLIS_REFINE
        if (seeds) scale=__half2float(__ushort_as_half(seeds[index].scale));
#endif
        winner=~0ull;
        pin=0;
    }
    float levels[4][4];
    #pragma unroll
    for (U hi=0;hi<4;++hi)
        #pragma unroll
        for (U c=0;c<4;++c)
            levels[hi][c]=table[hi*states+t*4+c];
    __syncthreads();
    constexpr U passes=circular ? 2 : 1;
    #pragma unroll 1
    for (U pass=0;pass<passes;++pass) {
        const bool estimate=circular && pass==0;
        #pragma unroll
        for (U i=0;i<4;++i)
            costs[0][i*lanes+t]=(estimate || i*lanes+t==pin) ? 0.f : __builtin_inff();
        __syncthreads();
        #pragma unroll 1
        for (U step=0;step<64;++step) {
            const U j=estimate ? (step+32)&63 : step;
            float best[4];
            U high[4];
            #pragma unroll
            for (U hi=0;hi<4;++hi) {
                float prev=costs[step&1][hi*lanes+t];
                #pragma unroll
                for (U c=0;c<4;++c) {
                    const float residual=fmaf(-scale,levels[hi][c],x[j]);
                    const float v=fmaf(residual*residual,d[j],prev);
                    if (hi==0 || v<best[c]) { best[c]=v; high[c]=hi; }
                }
            }
            U bits=0;
            #pragma unroll
            for (U c=0;c<4;++c) {
                costs[1-(step&1)][4*t+c]=best[c];
                bits|=high[c]<<(2*c);
            }
            history[step][t]=static_cast<unsigned char>(bits);
            __syncthreads();
        }
        // Nonnegative FP32 bit patterns sort numerically. Break final
        // ties by choosing the smallest terminal state.
        if (!circular || estimate) {
            unsigned long long key=~0ull;
            #pragma unroll
            for (U c=0;c<4;++c) {
                const U i=t*4+c;
                const auto k=(static_cast<unsigned long long>(__float_as_uint(costs[0][i]))<<10)|i;
                key=k<key ? k : key;
            }
            #pragma unroll
            for (U mask=16;mask;mask>>=1) {
                auto k=__shfl_xor(key,mask,32);
                key=k<key ? k : key;
            }
            if ((t&31)==0) atomicMin(&winner,key);
            __syncthreads();
        }
        if (t==0) {
            U low=(circular && !estimate) ? pin : U(winner)&1023;
            if (estimate) {
                // Step 32 consumed x[0]. Undo the last half to estimate
                // the state immediately before x[0] for the closed pass.
                for (int j=63;j>=32;--j) low=parent(low,history[j][low>>2]);
                pin=low;
            } else {
                U path[4]{};
                #pragma unroll
                for (int k=3;k>=0;--k) {
                    U word=0;
                    #pragma unroll
                    for (int j=15;j>=0;--j) {
                        word=(word<<2)|(low&3);
                        low=parent(low,history[16*k+j][low>>2]);
                    }
                    path[k]=word;
                }
#if TRELLIS_RERANK || TRELLIS_REFINE
                // The following cooperative fit uses the whole block.
                for (U k=0;k<4;++k) trials[index].words[k]=path[k];
#else
                trials[index]=fit_path(x,d,table,1,0,energy,path,pin);
#endif
            }
        }
        __syncthreads();
    }
}
} // namespace vit
