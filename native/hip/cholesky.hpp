#pragma once
#include "common.hpp"

// Right-looking Cholesky for small dense FP64 matrices. The matrix is
// column-major. All admitted dimensions are already multiples of 64.
namespace tiled_hip {
constexpr int T = 32;

__global__ void panel(double* a, int n, int base, int* info) {
    __shared__ double tile[T][T+1];
    const int row = threadIdx.x % T, lane = threadIdx.x / T;
    a += size_t(blockIdx.z)*n*n + base*(n+1);
    info += blockIdx.z;
    for (int col=lane; col<T; col+=8)
        tile[col][row] = a[col*n+row];
    __syncthreads();
    for (int k=0; k<T; ++k) {
        if (threadIdx.x==0) {
            double pivot=tile[k][k];
            if (!(pivot > 0) || !__builtin_isfinite(pivot)) {
                atomicCAS(info,0,base+k+1);
                pivot=1.;
            }
            tile[k][k]=sqrt(pivot);
        }
        __syncthreads();
        if (lane==0 && row>k) tile[k][row] /= tile[k][k];
        __syncthreads();
        for (int col=k+1+lane; col<T; col+=8)
            if (row>=col) tile[col][row] = fma(-tile[k][row],tile[k][col],tile[col][row]);
        __syncthreads();
    }
    for (int col=lane; col<T; col+=8)
        if (row>=col) a[col*n+row] = tile[col][row];
}

#if TRELLIS_SOLVE_ROWS
// A wave owns T adjacent rows. Each lane keeps a full row of residuals
// and contributes one coefficient of the current diagonal-tile column.
__global__ void solve(double* a, int n, int base) {
    a += size_t(blockIdx.z)*n*n + base*(n+1);
    const int lane=threadIdx.x, row=T+blockIdx.x*T+lane;
    double v[T];
    #pragma unroll
    for (int col=0; col<T; ++col) v[col]=a[col*n+row];
    #pragma unroll
    for (int k=0; k<T; ++k) {
        double coeff=a[k*n+lane];
        v[k]/=__shfl(coeff,k,T);
        #pragma unroll
        for (int col=0; col<T; ++col)
            if (col>k) v[col]=fma(-__shfl(coeff,col,T),v[k],v[col]);
    }
    #pragma unroll
    for (int col=0; col<T; ++col) a[col*n+row]=v[col];
}
#else
// Each wave solves a row against the diagonal tile. Keep the 32 residuals
// in registers, broadcasting the new component after each pivot.
__global__ void solve(double* a, int n, int base) {
    a += size_t(blockIdx.z)*n*n;
    int col=threadIdx.x%T, row=base+T+blockIdx.x*8+threadIdx.x/T;
    double v=a[(base+col)*n+row];
    #pragma unroll
    for (int k=0; k<T; ++k) {
        double coeff=a[(base+k)*n+base+col];
        if (col==k) v/=coeff;
        double solved=__shfl(v,k,T);
        if (col>k) v=fma(-coeff,solved,v);
    }
    a[(base+col)*n+row]=v;
}
#endif

#if TRELLIS_UPDATE_REUSE
constexpr int update_threads = 128;
#else
constexpr int update_threads = 256;
#endif

// One workgroup performs a rank-32 update on a lower triangular tile.
__global__ void update(double* a, int n, int base) {
#ifdef TRELLIS_COMPACT
    // Enumerate the lower triangle row by row. At most 511 trailing
    // tiles per dimension. Use integer bounds to guard sqrt rounding.
    int id=blockIdx.x;
    int row=int((sqrtf(8.f*id+1.f)-1.f)*.5f);
    if (row*(row+1)/2>id) --row;
    if ((row+1)*(row+2)/2<=id) ++row;
    int colTile=id-row*(row+1)/2;
#else
    int row=blockIdx.x, colTile=blockIdx.y;
    if (row<colTile) return;
#endif
    a += size_t(blockIdx.z)*n*n;
    __shared__ double left[T][T+1], right[T][T+1];
    int i=threadIdx.x%T, j=threadIdx.x/T;
    int r=base+T+T*row, c=base+T+T*colTile;
    for (int k=j; k<T; k+=update_threads/T) {
        left[k][i]=a[(base+k)*n+r+i];
        right[k][i]=a[(base+k)*n+c+i];
    }
    __syncthreads();
#if TRELLIS_UPDATE_REUSE
    // Two half-waves cover different output columns. Each lane reuses
    // four right-panel values across two rows, accumulating in k order.
    const int x=threadIdx.x%16, y=threadIdx.x/16;
    double sum[2][4]{};
    #pragma unroll 4
    for (int k=0; k<T; ++k) {
        double a0=left[k][x], a1=left[k][x+16];
        #pragma unroll
        for (int q=0; q<4; ++q) {
            double b=right[k][y+8*q];
            sum[0][q]=fma(a0,b,sum[0][q]);
            sum[1][q]=fma(a1,b,sum[1][q]);
        }
    }
    #pragma unroll
    for (int q=0; q<4; ++q) {
        int col=c+y+8*q;
        if (r+x>=col) a[col*n+r+x]-=sum[0][q];
        if (r+x+16>=col) a[col*n+r+x+16]-=sum[1][q];
    }
#else
    double sum[4]{};
    #pragma unroll 4
    for (int k=0;k<T;++k) {
        #pragma unroll
        for (int q=0;q<4;++q) sum[q]=fma(left[k][i],right[k][j+8*q],sum[q]);
    }
    for (int q=0;q<4;++q) {
        int col=c+j+8*q;
        if (r+i>=col) a[col*n+r+i]-=sum[q];
    }
#endif
}

inline void cholesky(double* a, int n, int* info, int batch, hipStream_t stream) {
    HIP_CHECK(hipMemsetAsync(info,0,batch*sizeof(int),stream));
    for (int base=0; base<n; base+=T) {
        panel<<<dim3(1,1,batch),256,0,stream>>>(a,n,base,info);
        HIP_CHECK(hipGetLastError());
        MARK(4);
        int tail=(n-base-T)/T;
        if (tail) {
#if TRELLIS_SOLVE_ROWS
            solve<<<dim3(tail,1,batch),T,0,stream>>>(a,n,base);
#else
            solve<<<dim3(tail*4,1,batch),256,0,stream>>>(a,n,base);
#endif
            HIP_CHECK(hipGetLastError());
            MARK(5);
#ifdef TRELLIS_COMPACT
            update<<<dim3(tail*(tail+1)/2,1,batch),update_threads,0,stream>>>(a,n,base);
#else
            update<<<dim3(tail,tail,batch),update_threads,0,stream>>>(a,n,base);
#endif
            HIP_CHECK(hipGetLastError());
            MARK(6);
        }
    }
}
} // namespace tiled_hip
