#pragma once

// A wave contains 32 / W independent beams. Each lane owns one survivor
// and its 128-bit history. No state deduplication, as in the scalar control.
namespace wide {
constexpr U W = lanes_per_row;
static_assert(W == 8 || W == 16 || W == 32);

struct Candidate {
    float cost;
    U index; // previous rank * 4 + symbol, also the stable tie breaker
};

__device__ __forceinline__ Candidate select(Candidate a, Candidate b, bool high) {
    const bool less = a.cost < b.cost || (a.cost == b.cost && a.index < b.index);
    return less != high ? a : b;
}

__device__ __forceinline__ Candidate exchange(Candidate x, U mask, bool high) {
    Candidate peer{__shfl_xor(x.cost,mask,W), __shfl_xor(x.index,mask,W)};
    return select(x,peer,high);
}

// Merge a pair of oppositely sorted lists. The mirrored half containing
// the W largest keys cannot survive. Sort only the W smaller keys.
__device__ __forceinline__ Candidate merge(Candidate a, Candidate b, U lane, bool descending) {
    Candidate best = select(a,b,false);
    #pragma unroll
    for (U d=W/2; d; d>>=1)
        best = exchange(best,d,((lane & d) != 0) != descending);
    return best;
}

__device__ __forceinline__ Candidate top(Candidate (&v)[4], U lane) {
    // Sort symbol columns in alternating directions using bitonic networks.
    #pragma unroll
    for (U size=2; size<=W; size*=2) {
        #pragma unroll
        for (U d=size/2; d; d>>=1) {
            const bool high = ((lane & d) != 0) != ((lane & size) != 0);
            #pragma unroll
            for (U c=0; c<4; ++c)
                v[c]=exchange(v[c],d,high != (size==W && (c&1)));
        }
    }
    const auto a=merge(v[0],v[1],lane,false);
    const auto b=merge(v[2],v[3],lane,true);
    return merge(a,b,lane,false);
}

__device__ inline void search(const float* target,const float* diagonal,
                              const float* levels,U rows,U row,float scale,U (&path)[4]) {
    const U lane=threadIdx.x%W;
    float cost=lane ? 1e30f : 0.f;
    U state=0;
    #pragma unroll 1
    for (U j=0; j<64; ++j) {
        const U base=(state<<2)&4095;
        const float x=target[j*rows+row];
        Candidate children[4];
        #pragma unroll
        for (U c=0; c<4; ++c) {
            const float d=fmaf(-scale,levels[base+c],x);
            children[c]={fmaf(d*d,diagonal[j],cost),4*lane+c};
        }
        Candidate best=top(children,lane);
        const U parent=best.index>>2, code=best.index&3;
        cost=best.cost;
        state=__shfl(base,parent,W)+code;
        U h=__shfl(path[0],parent,W);
        #pragma unroll
        for (U t=0; t<4; ++t) {
            const U carry=t==3 ? code : __shfl(path[t+1],parent,W);
            path[t]=(h>>2)|(carry<<30);
            h=carry;
        }
    }
}
} // namespace wide
