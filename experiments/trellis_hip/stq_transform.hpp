#pragma once
// Adapted from Sushi src/bento/codecs/quantize.zig. See sushi_pair.hpp for MIT notice and revision.
#include "common.hpp"

namespace stq_transform {
// Each block transforms four independent length-128 runs. For the row axis
// adjacent threads work on adjacent columns of the same four-column strip.
template<class T, bool Rows>
static __global__ void fwht(T* a, unsigned m) {
    __shared__ T tile[512];
    const unsigned t = threadIdx.x;
    const unsigned base = Rows ? blockIdx.y * 128 * m + blockIdx.x * 4 : blockIdx.x * 512;
    const unsigned off = Rows ? (t / 4) * m + t % 4 : t;
    const unsigned half = Rows ? 64 * m : 256;
    tile[t] = a[base + off];
    tile[t + 256] = a[base + off + half];
    #pragma unroll
    for (unsigned h = 1; h <= 64; h *= 2) {
        __syncthreads();
        const unsigned step = Rows ? 4 * h : h;
        const unsigned i = t + (t & ~(step - 1));
        const T x = tile[i], y = tile[i + step];
        tile[i] = x + y;
        tile[i + step] = x - y;
    }
    __syncthreads();
    // Reciprocal of sqrt(128) rounded first to T, matching Zig.
    constexpr T scale = sizeof(T) == 4 ? T(0x1.6a09e6p-4f) : T(0x1.6a09e667f3bccp-4);
    a[base + off] = tile[t] * scale;
    a[base + off + half] = tile[t + 256] * scale;
}

template<class T, bool Rows>
inline void transform(T* a, unsigned n, unsigned m) {
    if (!n || !m || n % 128 || m % 128) throw std::runtime_error("Expected multiples of 128");
    const dim3 grid = Rows ? dim3(m / 4, n / 128) : dim3(n * m / 512);
    fwht<T, Rows><<<grid, 256>>>(a, m);
    HIP_CHECK(hipGetLastError());
}
inline void cols(float* a, unsigned n, unsigned m) { transform<float, false>(a, n, m); }
inline void rows(float* a, unsigned n, unsigned m) { transform<float, true>(a, n, m); }

// Widen operands for IEEE rounding even with approximate HIP FP32 division/sqrt.
__device__ inline float divide(float a, float b) { return float(double(a) / double(b)); }
__device__ inline float root(float x) { return float(__builtin_sqrt(double(x))); }
__device__ inline float clamp_scale(float x) {
    return copysignf(fmaxf(fabsf(x), 1e-10f), x);
}

// One thread per channel. Preserve both levels of the ordered RMS sum.
template<bool Input>
static __global__ void rms(const float* w, unsigned n, unsigned m, const float* signs, float* dst) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned count = Input ? m : n;
    float total = 0;
    for (unsigned start = 0; start < count; start += 32) {
        float block = 0;
        #pragma unroll
        for (unsigned j = start; j < start + 32; ++j) {
            float x = w[Input ? i * m + j : j * m + i];
            block += x * x;
        }
        total += block;
    }
    float s = root(divide(total, float(count)));
    if (Input) {
        if (fabsf(s) < 1e-30f) s = 0.1f;
        s = clamp_scale(divide(signs[i] * s, -1.24371088f));
    }
    dst[i] = s;
}

static __global__ void output_scales(const float* h, const float* signs, float* rms_out,
                                     float* svh, unsigned n, unsigned m) {
    __shared__ float diag[2048], damp;
    __shared__ double out_mean;
    __shared__ bool apply;
    const unsigned t = threadIdx.x;
    for (unsigned i = t; i < n; i += blockDim.x) diag[i] = fmaxf(h[i * (n + 1)], 0.f);
    __syncthreads();
    if (!t) {
        double sum = 0, total = 0;
        for (unsigned i = 0; i < n; ++i) sum += diag[i];
        for (unsigned i = 0; i < m; ++i) total += rms_out[i];
        out_mean = total / m;
        double mean = sum / n;
        apply = __builtin_isfinite(mean) && mean >= 1e-20;
        damp = float(double(0.025f) * mean);
    }
    __syncthreads();
    if (apply) {
        for (unsigned i = t; i < n; i += blockDim.x) diag[i] = root(diag[i] + damp);
        // Descending bitonic sort. Each comparator owns both members.
        for (unsigned k = 2; k <= n; k *= 2) {
            for (unsigned step = k / 2; step; step /= 2) {
                __syncthreads();
                for (unsigned j = t; j < n / 2; j += blockDim.x) {
                    unsigned i = j + (j & ~(step - 1));
                    float x = diag[i], y = diag[i + step];
                    if ((i & k) ? x > y : x < y) {
                        diag[i] = y;
                        diag[i + step] = x;
                    }
                }
            }
        }
        __syncthreads();
        if (!t) {
            double top = 0, all = 0;
            for (unsigned i = 0; i < n; ++i) {
                if (i < n / 50) top += diag[i];
                all += diag[i];
            }
            apply = top / all < 0.15;
        }
    }
    __syncthreads();
    for (unsigned i = t; i < m; i += blockDim.x) {
        float o = out_mean <= 1e-30 ? 0.f : divide(rms_out[i], float(out_mean));
        float s = signs[i];
        bool tiny = fabsf(o) < 1e-30f;
        if (apply) s = clamp_scale(s * (tiny ? 0.1f : o));
        rms_out[i] = s; // Divisor remains nonzero even for a dead column.
        svh[i] = tiny ? 0.f : s;
    }
}

template<bool Input>
static __global__ void normalize(const float* src, const float* scales, float* dst, unsigned m) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    dst[i] = divide(src[i], scales[Input ? i / m : i % m]);
}
static __global__ void rotate(const float* h, const float* suh, double* rotated, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    rotated[i] = double(h[i]) * suh[i / n] * suh[i % n];
}

inline void run(const float* w, const float* h, const float* sign_in, const float* sign_out,
                float* inner, float* suh, float* svh, double* rotated, unsigned n, unsigned m) {
    if ((n != 512 && n != 2048) || (m != 512 && m != 2048))
        throw std::runtime_error("Unsupported Qwen transform dimensions");
    Buffer<float> scales(m);
    rms<false><<<m / 128, 128>>>(w, n, m, nullptr, scales.p);
    HIP_CHECK(hipGetLastError());
    output_scales<<<1, 256>>>(h, sign_out, scales.p, svh, n, m);
    HIP_CHECK(hipGetLastError());
    normalize<false><<<n * m / 256, 256>>>(w, scales.p, inner, m);
    HIP_CHECK(hipGetLastError());
    cols(inner, n, m);
    rms<true><<<n / 128, 128>>>(inner, n, m, sign_in, suh);
    HIP_CHECK(hipGetLastError());
    normalize<true><<<n * m / 256, 256>>>(inner, suh, inner, m);
    HIP_CHECK(hipGetLastError());
    rows(inner, n, m);
    rotate<<<n * n / 256, 256>>>(h, suh, rotated, n);
    HIP_CHECK(hipGetLastError());
    transform<double, true>(rotated, n, n);
    transform<double, false>(rotated, n, n);
}
} // namespace stq_transform
