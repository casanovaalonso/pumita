#pragma once
#include "common.hpp"
using U = unsigned;
#ifdef TRELLIS_WAVE_TIMELINE
struct WaveSpan { long long begin,end; };
#endif
struct Block { unsigned short scale, codes[8]; };
static_assert(sizeof(Block) == 18);
#if TRELLIS_RERANK || TRELLIS_REFINE
using TrialLoss = double;
#else
using TrialLoss = float;
#endif
struct Trial { TrialLoss error; U scale; U words[4]; };
#ifndef TRELLIS_SCALE_TRIALS
#define TRELLIS_SCALE_TRIALS 3
#endif
constexpr U scale_trials=TRELLIS_SCALE_TRIALS;
static_assert(scale_trials==3 || scale_trials==9);
__device__ inline float scale_seed(U trial) {
    // Keep the original three paths first, including their tie priority.
    if constexpr (scale_trials==9) {
        constexpr float extra[]{.6f,.7f,.9f,1.1f,1.3f,1.4f};
        if (trial>=3) return extra[trial-3];
    }
    return .8f+.2f*trial;
}
#ifdef TRELLIS_SCALAR_CONTROL
constexpr U search_threads=128;
constexpr U feedback_rows=1;
#else
constexpr U search_threads=256;
constexpr U feedback_rows=4;
#endif
#ifndef TRELLIS_BEAM_WIDTH
#define TRELLIS_BEAM_WIDTH 4
#endif
#if TRELLIS_BEAM_WIDTH > 4
constexpr U lanes_per_row=TRELLIS_BEAM_WIDTH;
#include "wide.hpp"
#elif defined(TRELLIS_WAVE32)
constexpr U lanes_per_row=4;
#else
constexpr U lanes_per_row=1;
#endif

// Keep all four survivors addressable in registers. A variable array
// subscript on this path can force the compiler to use per-thread scratch.
__device__ inline U select_parent(U parent,U a,U b,U c,U d) {
    return parent<2 ? (parent==0 ? a : b) : (parent==2 ? c : d);
}

#ifdef TRELLIS_WAVE32
// Eight independent searches per wave32. Each four-lane subgroup owns
// the four ordered survivors and evaluates four symbols per lane.
__device__ inline void cooperative(const float* target,const float* diagonal,
                                   const float* levels,U rows,U row,float scale,
                                   U (&path)[4]) {
    const U lane=threadIdx.x%4;
    U state=0;
    float cost=lane ? 1e30f : 0.f;
    #pragma unroll 1
    for (U j=0;j<64;++j) {
        const U base=(state<<2)&4095;
        const float x=target[j*rows+row];
        float error[4];
        #pragma unroll
        for (U c=0;c<4;++c) {
            float d=fmaf(-scale,levels[base+c],x);
            error[c]=fmaf(d*d,diagonal[j],cost);
        }
        U parent=0, code=0;
        #pragma unroll
        for (U k=0;k<4;++k) {
            float best=error[0];
            U index=lane*4;
            #pragma unroll
            for (U t=1;t<4;++t) {
                if (error[t]<best) { best=error[t]; index=lane*4+t; }
            }
            #pragma unroll
            for (U mask=1;mask<=2;mask*=2) {
                float other=__shfl_xor(best,mask,4);
                U candidate=__shfl_xor(index,mask,4);
                if (other<best || (other==best && candidate<index)) {
                    best=other;
                    index=candidate;
                }
            }
            #pragma unroll
            for (U t=0;t<4;++t) if (index==lane*4+t) error[t]=1e30f;
            if (lane==k) { cost=best; parent=index>>2; code=index&3; }
        }
        state=__shfl(base,parent,4)+code;
        U h=__shfl(path[0],parent,4);
        #pragma unroll
        for (U t=0;t<4;++t) {
            U carry=t==3 ? code : __shfl(path[t+1],parent,4);
            path[t]=(h>>2)|(carry<<30);
            h=carry;
        }
    }
}
#endif

__device__ inline Trial fit_path(const float* target,const float* diagonal,const float* levels,
                                  U rows,U row,float energy,const U (&path)[4],U state0) {
    Trial result{};
    float xy=0, yy=0;
    #pragma unroll
    for (U t=0;t<4;++t) {
        result.words[t]=path[t];
        for (U i=0;i<16;++i) {
            U j=16*t+i;
            state0=((state0<<2)|((path[t]>>(2*i))&3))&4095;
            float value=levels[state0];
            xy+=value*target[j*rows+row]*diagonal[j];
            yy+=value*value*diagonal[j];
        }
    }
    // Match the observed gfx1201 Vulkan packing path. Keep the two
    // weighted norm reductions above uncontracted (-ffp-contract=off).
    float fitted=fmaxf(0.f,xy*__builtin_amdgcn_rcpf(fmaxf(yy,1e-20f)));
    half h=__float2half_rz(fitted);
    result.scale=__half_as_ushort(h);
    float d=__half2float(h);
    result.error=fitted>65504.f ? 1e30f : fmaf(d,fmaf(d,yy,-2.f*xy),energy);
    return result;
}

#if TRELLIS_VITERBI
#include "viterbi.hpp"
#if TRELLIS_RERANK || TRELLIS_REFINE
#include "rerank.hpp"
#endif
#endif

// Trials for one matrix row run independently. Keep the four survivors
// ordered by cost, then parent and symbol as in trellis_encode.comp.
template<bool Direct>
__global__ void search(const float* target, const float* diagonal, const float* table,
                       Trial* trials, U rows, U n
#ifdef TRELLIS_WAVE_TIMELINE
                       ,WaveSpan* spans
#endif
                       ) {
#ifdef TRELLIS_WAVE_TIMELINE
    const long long begin=wall_clock64();
    asm volatile("" ::: "memory");
#endif
    const U expert = blockIdx.z;
    target += expert*rows*64;
    trials += expert*rows*scale_trials;
    diagonal += expert*n;
    const float* levels=table;
    if constexpr (!Direct) {
        __shared__ float local[4096];
        for (U i=threadIdx.x; i<4096; i+=blockDim.x) local[i]=table[i];
        __syncthreads();
        levels=local;
    }
    U row = blockIdx.x * blockDim.x + threadIdx.x;
    row/=lanes_per_row;
    if (row >= rows) return;
    float energy = 0;
    for (U j=0; j<64; ++j) {
        float x = target[j*rows+row];
        energy=fmaf(x,x,energy);
    }
    // Keep correctly rounded sqrt. Native gfx1201 sqrt can shift the beam by one ULP.
    float scale = sqrtf(energy/64.f) * scale_seed(blockIdx.y);
#if TRELLIS_BEAM_WIDTH > 4
    U history[1][4]{};
    wide::search(target,diagonal,levels,rows,row,scale,history[0]);
    if (threadIdx.x%lanes_per_row) return;
#elif defined(TRELLIS_WAVE32)
    U history[1][4]{};
    cooperative(target,diagonal,levels,rows,row,scale,history[0]);
    if (threadIdx.x%4) return;
#else
    U state[4]{}, history[4][4]{};
    float cost[4] = {0,1e30f,1e30f,1e30f};
    #pragma unroll 1
    for (U j=0; j<64; ++j) {
        float x = target[j*rows+row], error[16];
        U base[4];
        #pragma unroll
        for (U i=0; i<4; ++i) {
            base[i] = (state[i]<<2)&4095;
            #pragma unroll
            for (U c=0; c<4; ++c) {
                float d = fmaf(-scale,levels[base[i]+c],x);
                error[4*i+c] = fmaf(d*d,diagonal[j],cost[i]);
            }
        }
        U next[4][4];
        #pragma unroll
        for (U k=0; k<4; ++k) {
            U winner=0;
            float best=error[0];
            #pragma unroll
            for (U t=1; t<16; ++t) {
                bool better = error[t]<best;
                winner = better ? t : winner;
                best = better ? error[t] : best;
            }
            #pragma unroll
            for (U t=0; t<16; ++t) if (winner==t) error[t]=1e30f;
            U parent=winner>>2, code=winner&3;
            cost[k]=best;
#ifdef TRELLIS_SCALAR_CONTROL
            state[k]=base[parent]+code;
            #pragma unroll
            for (U t=0;t<4;++t) {
                U carry=t==3 ? code : history[parent][t+1];
                next[k][t]=(history[parent][t]>>2)|(carry<<30);
            }
#else
            state[k]=select_parent(parent,base[0],base[1],base[2],base[3])+code;
            U h=select_parent(parent,history[0][0],history[1][0],history[2][0],history[3][0]);
            #pragma unroll
            for (U t=0; t<4; ++t) {
                U carry=t==3 ? code : select_parent(parent,history[0][t+1],history[1][t+1],
                                                     history[2][t+1],history[3][t+1]);
                next[k][t]=(h>>2)|(carry<<30);
                h=carry;
            }
#endif
        }
        #pragma unroll
        for (U k=0;k<4;++k)
            #pragma unroll
            for (U t=0;t<4;++t) history[k][t]=next[k][t];
    }
#endif
    trials[blockIdx.y*rows+row]=fit_path(target,diagonal,levels,rows,row,energy,history[0],0);
#ifdef TRELLIS_WAVE_TIMELINE
    asm volatile("" ::: "memory");
    const long long end=wall_clock64();
    if (spans && threadIdx.x%32==0)
        spans[(expert*3+blockIdx.y)*(rows/32)+row/32]={begin,end};
#endif
}

struct SearchPlan {
    U threads=search_threads;
    bool direct=false;
#ifdef TRELLIS_WAVE_TIMELINE
    WaveSpan* spans=nullptr;
#endif
    void launch(const float* target,const float* diagonal,const float* table,Trial* trials,
                U rows,U n,U batch,hipStream_t stream) const {
#if TRELLIS_VITERBI
        vit::solve<<<dim3(rows,scale_trials,batch),vit::lanes,0,stream>>>(
            target,diagonal,table,trials,rows,n);
#else
        const U perBlock=threads/lanes_per_row;
        const dim3 grid((rows+perBlock-1)/perBlock,scale_trials,batch);
#ifdef TRELLIS_WAVE_TIMELINE
        if (direct)
            search<true><<<grid,threads,0,stream>>>(target,diagonal,table,trials,rows,n,spans);
        else
            search<false><<<grid,threads,0,stream>>>(target,diagonal,table,trials,rows,n,spans);
#else
        if (direct)
            search<true><<<grid,threads,0,stream>>>(target,diagonal,table,trials,rows,n);
        else
            search<false><<<grid,threads,0,stream>>>(target,diagonal,table,trials,rows,n);
#endif
#endif
        HIP_CHECK(hipGetLastError());
    }
};

inline SearchPlan search_plan(U threads,U direct) {
    if ((threads!=256 && threads!=384 && threads!=512) || direct>1)
        throw std::runtime_error("Invalid search configuration");
    return {threads,direct!=0};
}

// One 64-lane block per row. Commit codes directly to the GGUF ABI and
// decode all overlapping six-symbol windows in parallel for the next step.
__global__ void commit(const Trial* trials, const float* table, const float* weights,
                       float* errors, Block* output, U rows, U n, U lo, int* invalid) {
    U row=blockIdx.x, j=threadIdx.x;
    const size_t offset = size_t(blockIdx.z)*rows*n;
    weights += offset;
    errors += offset;
    output += offset/64;
    trials += blockIdx.z*rows*scale_trials;
#if TRELLIS_RERANK || TRELLIS_REFINE
    // The full-block objective scales with the unnormalized Gram.
    TrialLoss best=__builtin_inf();
#else
    TrialLoss best=1e30f;
#endif
    U chosen=row;
    for (U t=0;t<scale_trials;++t) {
        U index=t*rows+row;
        if (trials[index].error<best) {
            chosen=index;
            best=trials[index].error;
        }
    }
    const Trial& path=trials[chosen];
    U bits=path.scale ? path.scale : 1;
    Block& out=output[(row*n+lo)/64];
    if (j==0) {
#if TRELLIS_RERANK || TRELLIS_REFINE
        if (bits>=0x7c00 || !__builtin_isfinite(best)) atomicExch(invalid,1);
#else
        if (bits>=0x7c00 || best>=1e30f) atomicExch(invalid,1);
#endif
        out.scale=bits;
    }
    if (j<8) out.codes[j]=path.words[j/2]>>(16*(j%2));
    if (!lo) return;
    U word=j/16, shift=(j%16)*2, code=path.words[word];
#if TRELLIS_VITERBI == 2
    U prev=path.words[(word+3)&3];
#else
    U prev=word ? path.words[word-1] : 0;
#endif
    U window=shift>=10 ? code>>(shift-10) : (code<<(10-shift))|(prev>>(22+shift));
    U s=__brev(window&4095)>>20;
    s=((s&0x555)<<1)|((s&0xaaa)>>1);
    U pos=row*n+lo+j;
    errors[pos]=weights[pos]-__half2float(__ushort_as_half(bits))*table[s];
}
