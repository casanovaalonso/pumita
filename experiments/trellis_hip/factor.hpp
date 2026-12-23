#pragma once

#include "common.hpp"
#include "trace.hpp"
#ifdef TRELLIS_TILED
#include "cholesky.hpp"
#endif
#include <algorithm>
#include <stdexcept>
#include <string>

namespace gram_hip {

constexpr int max_batch = 32;
struct Damping { double ratios[max_batch]; };
struct RowCounts { unsigned values[max_batch]; };

// Each lane owns one matrix entry. Stage the opposite tile so both loads
// are contiguous. Divide in FP64 before averaging, as in compare_ember.moment.
__global__ void normalize_moments(const float* raw, double* gram, double* skew,
                                  int n, RowCounts counts) {
    const int t=threadIdx.x, x=t%16, y=t/16;
    const int r=16*blockIdx.y, c=16*blockIdx.x;
    const size_t base=size_t(blockIdx.z)*n*n;
    const size_t i=base+(r+y)*n+c+x;
    __shared__ float opposite[16][17];
    __shared__ double sums[256];
    opposite[y][x]=raw[base+(c+y)*n+r+x];
    __syncthreads();
    const double count=counts.values[blockIdx.z];
    const double a=double(raw[i])/count, b=double(opposite[x][y])/count;
    gram[i]=(a+b)*0.5;
    // ||A-A^T||_F <= 1e-5 ||A||_F. Nonfinite entries fail the final check.
    sums[t]=(a-b)*(a-b)-1e-10*(a*a);
    __syncthreads();
    for (int step=128;step;step/=2) {
        if (t<step) sums[t]+=sums[t+step];
        __syncthreads();
    }
    if (!t) skew[(blockIdx.z*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x]=sums[0];
}

__global__ void check_skew(const double* skew, int tiles, int* invalid) {
    __shared__ double sums[256];
    const int t=threadIdx.x;
    double sum=0;
    for (int i=t;i<tiles;i+=256) sum+=skew[blockIdx.x*tiles+i];
    sums[t]=sum;
    __syncthreads();
    for (int step=128;step;step/=2) {
        if (t<step) sums[t]+=sums[t+step];
        __syncthreads();
    }
    if (!t) invalid[blockIdx.x]=!__builtin_isfinite(sums[0]) || sums[0]>0;
}

// Inspect both directions so the reference operand of the relative
// tolerance is identical to numpy.allclose(gram, gram.T).
__global__ void validate(const double* a, int n, int* invalid) {
    a += size_t(blockIdx.z)*n*n;
    invalid += blockIdx.z;
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    double x=a[i], y=a[(i%n)*n+i/n];
    if (!__builtin_isfinite(x) || fabs(x-y)>1e-12+1e-5*fabs(y))
        atomicExch(invalid,1);
}

#ifndef TRELLIS_TILED
inline void check(hipsolverStatus_t status) {
    if (status != HIPSOLVER_STATUS_SUCCESS)
        throw std::runtime_error("hipSOLVER status " + std::to_string(int(status)));
}

struct Solver {
    hipsolverHandle_t handle{};
    Solver() { check(hipsolverCreate(&handle)); }
    Solver(const Solver&) = delete;
    Solver& operator=(const Solver&) = delete;
    ~Solver() { (void)hipsolverDestroy(handle); }

    int query(double* a, int n) {
        int size{};
        check(hipsolverDpotrf_bufferSize(handle, HIPSOLVER_FILL_MODE_LOWER, n, a, n, &size));
        if (size < 0) throw std::runtime_error("Invalid hipSOLVER workspace size");
        return size;
    }
};

#endif
inline int checked_width(int width) {
    if (width <= 0 || width % 64 || width > 16384)
        throw std::runtime_error("Expected a multiple of 64 up to 16384");
    return width;
}

inline int checked_batch(int n, int count) {
#ifndef TRELLIS_TILED
    if (count != 1) throw std::runtime_error("Batched Grams require tiled Cholesky");
#endif
    if (count < 1 || count > max_batch || size_t(n)*n*count > 0xffffffffu)
        throw std::runtime_error("Invalid Gram batch size");
    return count;
}

// Same signed H64 as experiments/ldlq_fp64/gram.hip. The first transpose
// makes the second rotation operate across the other axis. The result is
// already column-major for hipSOLVER.
template<bool transpose, unsigned height=1>
__global__ void rotate(const double* src, double* dst, int n) {
    src += size_t(blockIdx.z)*n*n;
    dst += size_t(blockIdx.z)*n*n;
    // Transpose eight rows together to avoid a full-width stride on stores.
    static_assert(height == 1 || (transpose && height == 8));
    __shared__ double lane[height][65];
    unsigned j = threadIdx.x % 64, y = threadIdx.x / 64;
    unsigned first = blockIdx.x / (n/64) * height, group = blockIdx.x % (n/64);
    unsigned row = first+y;
    unsigned col = j*(n/64) + group, i = col+1;
    double v = src[row*n + col];
    if (((i*2654435761u) ^ (i*i*2246822519u)) >> 31) v = -v;
    #pragma unroll
    for (unsigned bit=1; bit<32; bit*=2) {
        double partner = __shfl_xor(v, bit, 32);
        v = j & bit ? partner-v : v+partner;
    }
    lane[y][j] = v;
    __syncthreads();
    double other = lane[y][j ^ 32];
    v = j & 32 ? other-v : v+other;
    if constexpr (height > 1) {
        __syncthreads();
        lane[y][j] = v*0.125;
        __syncthreads();
        unsigned r = threadIdx.x % height, c = threadIdx.x / height;
        dst[(group*64+c)*n+first+r] = lane[r][c];
    } else if constexpr (transpose) {
        dst[(group*64+j)*n+row] = v*0.125;
    } else {
        dst[row*n+group*64+j] = v*0.125;
    }
}

// One block owns the diagonal. Read the whole trace before updating it.
__global__ void damp(double* a, int n, Damping damping, int* invalid) {
    a += size_t(blockIdx.z)*n*n;
    invalid += blockIdx.z;
    __shared__ double sums[128];
    int t = threadIdx.x;
    double sum = 0;
    for (int i=t; i<n; i+=128) sum += a[i*(n+1)];
    sums[t] = sum;
    __syncthreads();
    for (int offset=64; offset; offset/=2) {
        if (t < offset) sums[t] += sums[t+offset];
        __syncthreads();
    }
    double ridge = (sums[0]/n)*damping.ratios[blockIdx.z];
    if (t == 0) *invalid = !(ridge > 0 && __builtin_isfinite(ridge));
    for (int i=t; i<n; i+=128) a[i*(n+1)] += ridge;
}

__global__ void pack_lower(const double* a, float* lower, int n, int* invalid) {
    a += size_t(blockIdx.z)*n*n;
    lower += size_t(blockIdx.z)*n*n;
    invalid += blockIdx.z;
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    int row = i/n, col = i%n;
    float v = col <= row ? float(a[col*n+row]) : 0.f;
    if (!__builtin_isfinite(v)) atomicExch(invalid, 1);
    lower[i] = v;
}

// Solve L_block X = I by forward substitution. One workgroup handles a
// column of X, with a lane for each residual. The FP64 solution of each
// pivot stays in shared memory until all lanes finish the update.
__global__ void invert_blocks(const double* a, float* inverse, int n, int* invalid) {
    a += size_t(blockIdx.z)*n*n;
    inverse += size_t(blockIdx.z)*n*64;
    invalid += blockIdx.z;
    __shared__ double pivot;
    int col = blockIdx.x % 64, row = threadIdx.x;
    int base = blockIdx.x - col;
    a += base*(n+1);
    double v = row == col ? 1.0 : 0.0;
    for (int k=col; k<64; ++k) {
        if (row == k) pivot = v / a[k*n + k];
        __syncthreads();
        if (row == k) v = pivot;
        if (row > k) v -= a[k*n + row]*pivot;
        __syncthreads();
    }
    float result = float(v);
    if (!__builtin_isfinite(result)) atomicExch(invalid, 1);
    inverse[base*64 + row*64 + col] = result;
}

// The beam search weights rows by squared row norm of the local
// diagonal block of L, normalized to mean one within each block.
__global__ void normalize(const double* a, float* diagonal, int n, int* invalid) {
    a += size_t(blockIdx.z)*n*n;
    diagonal += size_t(blockIdx.z)*n;
    invalid += blockIdx.z;
    __shared__ double sums[64];
    int t = threadIdx.x;
    int base = blockIdx.x*64;
    double norm = 0;
    for (int k=0; k<=t; ++k) {
        double v = a[(base+k)*n + base+t];
        norm += v*v;
    }
    sums[t] = norm;
    __syncthreads();
    for (int offset=32; offset; offset/=2) {
        if (t < offset) sums[t] += sums[t+offset];
        __syncthreads();
    }
    float result = float(norm / (sums[0]/64.0));
    if (!(result > 0 && __builtin_isfinite(result))) atomicExch(invalid, 1);
    diagonal[base+t] = result;
}

} // namespace gram_hip

// Reuse this workspace for serial calls on the same HIP device. The
// caller supplies contiguous [batch,n,n] row-major FP64 matrices.
// Each output array is batch-major. The FP64 debug copy stores each
// matrix in column-major order, as required by the Cholesky solver.
struct Factor {
    const int n, batch;
private:
    const size_t elements;
    Buffer<double> a, b, skew;
#ifndef TRELLIS_TILED
    gram_hip::Solver solver;
    const int lwork;
    Buffer<double> work;
#endif
    Buffer<int> status;
    Buffer<float> l, inv, diag;
public:
    float *const lower, *const inverse, *const diagonal;

    explicit Factor(int width, int count=1)
        : n(gram_hip::checked_width(width)), batch(gram_hip::checked_batch(n,count)),
          elements(size_t(n)*n*batch), a(elements), b(elements), skew(elements/256),
#ifndef TRELLIS_TILED
          lwork(solver.query(a.p,n)), work(lwork ? lwork : 1),
#endif
          status(3*batch),
          l(elements), inv(size_t(batch)*n*64), diag(size_t(batch)*n),
          lower(l.p), inverse(inv.p), diagonal(diag.p) {}

    void read(double* dst) const {
        HIP_CHECK(hipMemcpy(dst,a.p,elements*sizeof(double),hipMemcpyDeviceToHost));
    }

    void prepare_moments(const float* raw, const unsigned* counts, bool adaptive=false) {
        if (!raw) throw std::runtime_error("Missing moments");
        HIP_CHECK(hipMemcpy(b.p,raw,elements*sizeof(float),hipMemcpyHostToDevice));
        from_device(reinterpret_cast<const float*>(b.p),counts,nullptr,adaptive);
    }

    void from_device(const float* raw, const unsigned* counts, hipStream_t stream=nullptr,
                     bool adaptive=false) {
        if (!counts) throw std::runtime_error("Missing counts");
        gram_hip::RowCounts rows{};
        gram_hip::Damping damping{};
        for (int i=0;i<batch;++i) {
            if (!counts[i]) throw std::runtime_error("Invalid Gram row count");
            rows.values[i]=counts[i];
            // Match HipEncoder.prepare_batch(samples=...) without materializing
            // an extra host FP64 Gram. The fixed-ridge default is unchanged.
            damping.ratios[i]=adaptive ? std::min(1.0,double(n)/counts[i]) : 0.05;
        }
        MARK(0);
        gram_hip::normalize_moments<<<dim3(n/16,n/16,batch),256,0,stream>>>(
            raw,a.p,skew.p,n,rows);
        HIP_CHECK(hipGetLastError());
        gram_hip::check_skew<<<batch,256,0,stream>>>(skew.p,n*n/256,status.p+2*batch);
        HIP_CHECK(hipGetLastError());
        MARK(1);
        finish(damping,stream);
    }

    void prepare(const double* hostGram, const double* ratios) {
        if (!hostGram || !ratios) throw std::runtime_error("Invalid Gram inputs");
        gram_hip::Damping damping{};
        for (int i=0; i<batch; ++i) {
            if (!(ratios[i]>0 && __builtin_isfinite(ratios[i])))
                throw std::runtime_error("Invalid Gram damping ratio");
            damping.ratios[i] = ratios[i];
        }
        HIP_CHECK(hipMemcpy(a.p, hostGram, elements*sizeof(double), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemset(status.p+2*batch,0,batch*sizeof(int)));
        const dim3 matrix(n*n/256,1,batch);
        gram_hip::validate<<<matrix,256>>>(a.p,n,status.p+2*batch);
        HIP_CHECK(hipGetLastError());
        finish(damping,nullptr);
    }

    void report(int* info) const {
        for (int i=0; i<batch; ++i) {
            if (info[2*batch+i]) throw std::runtime_error("Invalid Gram symmetry or nonfinite entries at batch " + std::to_string(i));
            if (info[i]) throw std::runtime_error("Dpotrf devInfo " + std::to_string(info[i]) +
                                                  " at batch " + std::to_string(i));
            if (info[batch+i]) throw std::runtime_error("Invalid Gram energy or LDLQ factors at batch " +
                                                        std::to_string(i));
        }
    }

    void copy_status(int* dst, hipStream_t stream) const {
        HIP_CHECK(hipMemcpyAsync(dst,status.p,3*batch*sizeof(int),hipMemcpyDeviceToHost,stream));
    }

private:
    void finish(gram_hip::Damping damping, hipStream_t stream) {
        const dim3 matrix(n*n/256,1,batch), rotations(n*n/64,1,batch);
        if (!stream) {
            int flags[gram_hip::max_batch];
            HIP_CHECK(hipMemcpy(flags,status.p+2*batch,batch*sizeof(int),hipMemcpyDeviceToHost));
            for (int i=0; i<batch; ++i)
                if (flags[i]) throw std::runtime_error("Invalid Gram symmetry or nonfinite entries at batch " + std::to_string(i));
        }
        if (n==1024)
            gram_hip::rotate<true,8><<<dim3(n*n/512,1,batch),512,0,stream>>>(a.p,b.p,n);
        else
            gram_hip::rotate<true><<<rotations,64,0,stream>>>(a.p,b.p,n);
        HIP_CHECK(hipGetLastError());
        gram_hip::rotate<false><<<rotations,64,0,stream>>>(b.p,a.p,n);
        HIP_CHECK(hipGetLastError());
        MARK(2);
        // First half tracks Cholesky pivots, second half numerical errors.
        int* invalid = status.p+batch;
        gram_hip::damp<<<dim3(1,1,batch),128,0,stream>>>(a.p,n,damping,invalid);
        HIP_CHECK(hipGetLastError());
        MARK(3);
#ifdef TRELLIS_TILED
        tiled_hip::cholesky(a.p,n,status.p,batch,stream);
#else
        gram_hip::check(hipsolverDpotrf(solver.handle,HIPSOLVER_FILL_MODE_LOWER,
                                       n,a.p,n,work.p,lwork,status.p));
#endif
        gram_hip::pack_lower<<<matrix,256,0,stream>>>(a.p,lower,n,invalid);
        HIP_CHECK(hipGetLastError());
        gram_hip::invert_blocks<<<dim3(n,1,batch),64,0,stream>>>(a.p,inverse,n,invalid);
        HIP_CHECK(hipGetLastError());
        gram_hip::normalize<<<dim3(n/64,1,batch),64,0,stream>>>(a.p,diagonal,n,invalid);
        HIP_CHECK(hipGetLastError());
        MARK(7);
        if (!stream) {
            int info[3*gram_hip::max_batch];
            HIP_CHECK(hipMemcpy(info,status.p,3*batch*sizeof(int),hipMemcpyDeviceToHost));
            report(info);
        }
    }
};
