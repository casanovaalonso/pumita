#pragma once
// Reuse the LDLQ error buffer after the last block. Decode the actual
// FP16 payload instead of subtracting a rounded residual from the input.
__global__ void reconstruct(const Block* packed, const float* table, float* q) {
    const Block& b=packed[blockIdx.x];
    const U j=threadIdx.x;
    U state=0;
    #pragma unroll
    for (U k=0;k<6;++k) {
        const U i=(j+64-k)&63;
        U code=(b.codes[i/8]>>(2*(i%8)))&3;
#if TRELLIS_VITERBI != 2
        if (j<k) code=0;
#endif
        state|=code<<(2*k);
    }
    q[blockIdx.x*64+j]=__half2float(__ushort_as_half(b.scale))*table[state];
}

// H = LL^T includes the ridge. For each output channel minimize
// ||wL - g qL||^2, then fold a bounded gain into existing FP16 scales.
// Four output rows share each load of the triangular factor.
__global__ void channel_gain(const float* w,const float* q,const float* lower,
                             Block* packed,U rows,U n,int* invalid) {
    constexpr U R=4, lanes=128;
    const U row=blockIdx.x*R, t=threadIdx.x;
    const size_t base=(size_t(blockIdx.z)*rows+row)*n;
    w+=base;
    q+=base;
    lower+=size_t(blockIdx.z)*n*n;
    packed+=base/64;
    double num[R]{}, den[R]{};
    for (U j=t;j<n;j+=lanes) {
        float a[R]{}, b[R]{};
        // pack_lower zeros the strict upper triangle. Align the first
        // row across lanes to read consecutive L entries and broadcast
        // w and q without changing the order of the nonzero terms.
        #pragma unroll 4
        for (U k=j-t;k<n;++k) {
            float l=lower[k*n+j];
            #pragma unroll
            for (U r=0;r<R;++r) if (row+r<rows) {
                a[r]=fmaf(w[r*n+k],l,a[r]);
                b[r]=fmaf(q[r*n+k],l,b[r]);
            }
        }
        #pragma unroll
        for (U r=0;r<R;++r) {
            num[r]+=double(a[r])*b[r];
            den[r]+=double(b[r])*b[r];
        }
    }
    __shared__ double sums[2*R][lanes];
    #pragma unroll
    for (U r=0;r<R;++r) {
        sums[r][t]=num[r];
        sums[R+r][t]=den[r];
    }
    for (U d=lanes/2;d;d>>=1) {
        __syncthreads();
        if (t<d) {
            #pragma unroll
            for (U r=0;r<2*R;++r) sums[r][t]+=sums[r][t+d];
        }
    }
    __syncthreads();
    for (U r=0;r<R && row+r<rows;++r) {
        const double a=sums[r][0], b=sums[R+r][0];
        if (!__builtin_isfinite(a) || !__builtin_isfinite(b)) {
            if (!t) atomicExch(invalid,1);
            continue;
        }
        const float gain=b>0 ? float(fmin(1.2,fmax(0.8,a/b))) : 1.f;
        for (U i=t;i<n/64;i+=lanes) {
            auto& bits=packed[r*(n/64)+i].scale;
            U value=__half_as_ushort(__float2half_rn(gain*__half2float(__ushort_as_half(bits))));
            if (!value || value>=0x7c00) atomicExch(invalid,1);
            else bits=value;
        }
    }
}
