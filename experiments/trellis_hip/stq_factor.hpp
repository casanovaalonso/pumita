#pragma once
// Adapted from Sushi src/bento/codecs/quantize.zig (default GScale V2,
// Windows fallback). See sushi_pair.hpp for the pinned revision and MIT notice.
#include "common.hpp"

namespace stq_factor {

// Preserve the serial order of both diagonal means, including dead entries.
__global__ void repair(double* a, int n, double* mean) {
    double sum=0;
    int live=0;
    for (int i=0;i<n;++i) {
        double d=a[i*(n+1)];
        if (d>0) { sum+=d; ++live; }
    }
    const double fill=live ? sum/live : 1.;
    sum=0;
    for (int i=0;i<n;++i) {
        double& d=a[i*(n+1)];
        if (d==0) d=fill;
        sum+=d;
    }
    *mean=sum/n;
}

__global__ void prepare(const double* a, double* work, int n, const double* mean, double sigma) {
    int i=blockIdx.y, j=blockIdx.x*blockDim.x+threadIdx.x;
    if (j>i) return;
    double m=*mean;
    // Nonfinite off-diagonals also propagate to a failed pivot.
    work[i*n+j]=i==j ? (m>0 ? a[i*n+j]+m*sigma : -1.) : .5*(a[i*n+j]+a[j*n+i]);
}

// Zig ReleaseFast reduces @Vector(4,f64) in lane order, then folds the
// scalar tail. Do not contract the subtraction following the dot product.
__device__ inline double dot(const double* x, const double* y, int len) {
    double s[4]{};
    int k=0;
    for (;k+4<=len;k+=4) {
        #pragma unroll
        for (int t=0;t<4;++t) s[t]=fma(x[k+t],y[k+t],s[t]);
    }
    double v=s[0]+s[1]+s[2]+s[3];
    for (;k<len;++k) v=fma(x[k],y[k],v);
    return v;
}

__global__ void panel(double* a, int n, int base) {
    __shared__ double tile[64][65];
    const int i=threadIdx.x;
    a+=base*(n+1);
    for (int r=i;r<64;++r) tile[r][i]=a[r*n+i];
    __syncthreads();
    for (int j=0;j<64;++j) {
        double d=0;
        if (i>=j) d=tile[i][j]-dot(tile[i],tile[j],j);
        if (i==j) tile[j][j]=d>0 ? sqrt(d) : 0.;
        __syncthreads();
        if (i>j) tile[i][j]=d/tile[j][j];
        __syncthreads();
    }
    for (int r=i;r<64;++r) a[r*n+i]=tile[r][i];
}

__global__ void below(double* a, int n, int base) {
    // Pack the lower triangle. Every lane reads the same pivot row.
    __shared__ double tile[64*65/2], rows[32][65];
    int i=threadIdx.x;
    a+=base*(n+1);
    double* b=a+(64+32*blockIdx.x)*n;
    for (int k=i;k<4096;k+=32) {
        int r=k/64, c=k%64;
        if (c<=r) tile[r*(r+1)/2+c]=a[r*n+c];
    }
    for (int k=i;k<2048;k+=32) rows[k/64][k%64]=b[(k/64)*n+k%64];
    __syncthreads();
    for (int j=0;j<64;++j) {
        const double* pivot=tile+j*(j+1)/2;
        rows[i][j]=(rows[i][j]-dot(rows[i],pivot,j))/pivot[j];
    }
    __syncthreads();
    for (int k=i;k<2048;k+=32) b[(k/64)*n+k%64]=rows[k/64][k%64];
}

__global__ void trailing(double* a, int n, int base) {
    if (blockIdx.x>blockIdx.y) return;
    __shared__ double x[16][65], y[16][65];
    int r=base+64+16*blockIdx.y, c=base+64+16*blockIdx.x;
    for (int k=threadIdx.x;k<1024;k+=256) {
        x[k/64][k%64]=a[(r+k/64)*n+base+k%64];
        y[k/64][k%64]=a[(c+k/64)*n+base+k%64];
    }
    __syncthreads();
    int i=threadIdx.x/16, j=threadIdx.x%16;
    if (r+i>=c+j) a[(r+i)*n+c+j]-=dot(x[i],y[j],64);
}

// Return zero for rejected attempts. Reuse the maximum absolute value
// of the diagonal blocks as the optional global narrowing divisor.
__global__ void inspect(const double* a, int n, double* result) {
    __shared__ double maxima[256];
    double peak=0;
    int t=threadIdx.x;
    for (int k=t;k<n*16;k+=256) {
        int i=k/16, j=(i&~15)+k%16;
        if (j<=i) {
            double v=fabs(a[i*n+j]);
            if (v>peak) peak=v;
        }
    }
    maxima[t]=peak;
    __syncthreads();
    if (t) return;
    for (int k=1;k<256;++k) if (maxima[k]>peak) peak=maxima[k];
    double lo=a[0], hi=a[0];
    *result=0;
    for (int i=0;i<n;++i) {
        double d=a[i*(n+1)];
        if (!(d>0 && __builtin_isfinite(d))) return;
        if (d<lo) lo=d;
        if (d>hi) hi=d;
    }
    if (hi/lo<=1e7) *result=(peak>1e12 || peak<1e-12) ? peak : 1.;
}

__global__ void invert(const double* a, float* db, double* inv, int n, double scale, int* failed) {
    const int base=blockIdx.x*16, c=threadIdx.x;
    a+=base*(n+1);
    db+=base*16;
    inv+=base*16;
    for (int r=0;r<16;++r) {
        float v=r<c ? 0.f : float(a[r*n+c]/scale);
        if (!__builtin_isfinite(v) || (r==c && !(v>0))) atomicExch(failed,1);
        db[r*16+c]=v;
    }
    // invertLowerBlock deliberately uses separate multiply and add.
    inv[c*16+c]=1./a[c*n+c];
    for (int r=c+1;r<16;++r) {
        double sum=0;
        for (int m=c;m<r;++m) sum+=a[r*n+m]*inv[m*16+c];
        inv[r*16+c]=-sum/a[r*n+r];
    }
}

__global__ void narrow(const double* a, float* l, const double* inv, int n, int* failed) {
    int i=blockIdx.y*16+threadIdx.x/16, c=threadIdx.x%16, base=blockIdx.x*16;
    double sum=0;
    if (blockIdx.y>blockIdx.x)
        for (int m=c;m<16;++m) sum=fma(a[i*n+base+m],inv[(base+m)*16+c],sum);
    float v=float(sum);
    if (!__builtin_isfinite(v)) atomicExch(failed,1);
    l[i*n+base+c]=v;
}

inline void run(double* rotated, float* l, float* db, unsigned n) {
    if (!n || n%64 || n>2048 || !rotated || !l || !db)
        throw std::runtime_error("Invalid Sushi FP64 factor arguments");
    Buffer<double> work(n*n), mean(1), divisor(1), inv(n*16);
    Buffer<int> failed(1);
    repair<<<1,1>>>(rotated,n,mean.p);
    HIP_CHECK(hipGetLastError());
    double scale=0, sigma=double(0.025f);
    for (int attempt=0;attempt<=10;++attempt,sigma*=2.) {
        prepare<<<dim3(n/64,n),64>>>(rotated,work.p,n,mean.p,sigma);
        HIP_CHECK(hipGetLastError());
        for (unsigned base=0;base<n;base+=64) {
            panel<<<1,64>>>(work.p,n,base);
            HIP_CHECK(hipGetLastError());
            unsigned tail=n-base-64;
            if (tail) {
                below<<<tail/32,32>>>(work.p,n,base);
                HIP_CHECK(hipGetLastError());
                trailing<<<dim3(tail/16,tail/16),256>>>(work.p,n,base);
                HIP_CHECK(hipGetLastError());
            }
        }
        inspect<<<1,256>>>(work.p,n,divisor.p);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipMemcpy(&scale,divisor.p,sizeof(scale),hipMemcpyDeviceToHost));
        if (scale>0) break;
    }
    if (!scale) throw std::runtime_error("Sushi Hessian failed Cholesky or condition guard");
    HIP_CHECK(hipMemset(failed.p,0,sizeof(int)));
    invert<<<n/16,16>>>(work.p,db,inv.p,n,scale,failed.p);
    HIP_CHECK(hipGetLastError());
    narrow<<<dim3(n/16,n/16),256>>>(work.p,l,inv.p,n,failed.p);
    HIP_CHECK(hipGetLastError());
    int bad;
    HIP_CHECK(hipMemcpy(&bad,failed.p,sizeof(bad),hipMemcpyDeviceToHost));
    if (bad) throw std::runtime_error("Sushi block LDL narrowing failed");
}
} // namespace stq_factor
