#pragma once

namespace vit {
// The positive half nearest the unconstrained optimum minimizes the
// quadratic loss. Check both neighbors in FP64 to resolve rounding near
// a midpoint. Bit 1 is the smallest positive scale representable by commit.
__device__ inline U fit_half(double xy,double yy) {
    const double optimum=yy>0. ? fmin(65504.,fmax(0.,xy/yy)) : 0.;
    const U center=max(1u,U(__half_as_ushort(__float2half_rn(float(optimum)))));
    U best=center;
    double distance=fabs(optimum-__half2float(__ushort_as_half(center)));
    for (U bits=max(1u,center-1);bits<=min(0x7bffu,center+1);++bits) {
        double delta=fabs(optimum-__half2float(__ushort_as_half(bits)));
        if (delta<distance) { best=bits; distance=delta; }
    }
    return best;
}

// One workgroup per trial. Each lane decodes a six-symbol window, then
// projects x and y onto one column of the local lower-triangular factor.
// In diagonal mode the original Viterbi weights apply directly.
__global__ void score(const float* target,const float* diagonal,const float* table,
                      const float* lower,const Trial* paths,Trial* best,U rows,U n) {
    const U j=threadIdx.x, row=blockIdx.x, expert=blockIdx.z;
    const U index=(expert*scale_trials+blockIdx.y)*rows+row;
    const Trial& path=paths[index];
    U state=0;
    #pragma unroll
    for (U k=0;k<6;++k) if (circular || k<=j) {
        // A closed path starts with the last five symbols of this block.
        const U i=(j-k)&63;
        state|=((path.words[i/16]>>(2*(i%16)))&3)<<(2*k);
    }
    const float x=target[(expert*64+j)*rows+row], y=table[state];
#if TRELLIS_RERANK
    __shared__ float xs[64], ys[64];
    xs[j]=x;
    ys[j]=y;
    __syncthreads();
    lower+=size_t(expert)*n*n;
    double a=0, b=0;
    // pack_lower zeros the strict upper triangle. Align the first load
    // across each half-block for contiguous reads of L.
    #pragma unroll 4
    for (U i=j&32;i<64;++i) {
        const double coeff=lower[i*n+j];
        a+=coeff*xs[i];
        b+=coeff*ys[i];
    }
    constexpr double weight=1.;
#else
    const double a=x, b=y, weight=diagonal[expert*n+j];
#endif
    __shared__ double xy[64], yy[64];
    __shared__ U bits;
    xy[j]=weight*a*b;
    yy[j]=weight*b*b;
    for (U step=32;step;step/=2) {
        __syncthreads();
        if (j<step) {
            xy[j]+=xy[j+step];
            yy[j]+=yy[j+step];
        }
    }
    if (!j) bits=fit_half(xy[0],yy[0]);
    __syncthreads();
    // Score the stored scale using the residual to avoid cancellation.
    const double residual=a-__half2float(__ushort_as_half(bits))*b;
    xy[j]=weight*residual*residual;
    for (U step=32;step;step/=2) {
        __syncthreads();
        if (j<step) xy[j]+=xy[j+step];
    }
    if (!j && (paths==best || xy[0]<best[index].error)) {
        if (paths!=best)
            for (U k=0;k<4;++k) best[index].words[k]=path.words[k];
        best[index].error=xy[0];
        best[index].scale=bits;
    }
}
} // namespace vit
