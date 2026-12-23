#pragma once
// Adapted from Sushi quantize.zig (refitSvhFromLd). See sushi_pair.hpp for MIT notice.
namespace stq_refit {

__device__ inline unsigned short half_bits(float x) {
    return __half_as_ushort(__float2half_rn(x));
}

__device__ inline double half_value(unsigned short x) {
    return __half2float(__ushort_as_half(x));
}

// For |x| <= 65504, first round to a float with a sticky low bit.
// This prevents a double rounding at an exact half midpoint in float.
__device__ inline unsigned short round_half(double x) {
    float y = static_cast<float>(x);
    if (static_cast<double>(y) != x) {
        unsigned bits = __float_as_uint(y);
        if (!(bits & 1u))
            y = __uint_as_float(__builtin_fabs(x) > __builtin_fabs(double(y)) ? bits + 1 : bits - 1);
    }
    return half_bits(y);
}

__device__ inline unsigned short refit_column(double c, double d, float sv) {
    if (!__builtin_isfinite(sv)) return half_bits(sv);
    const auto initial = half_bits(sv < -65504.f ? -65504.f : sv > 65504.f ? 65504.f : sv);
    const double s = half_value(initial);
    if (s == 0 || !(d > 1e-12) || !__builtin_isfinite(c) || !__builtin_isfinite(d))
        return initial;
    const double ratio = (c / d) / s;
    const double opt = (ratio < 0.25 ? 0.25 : ratio > 4 ? 4 : ratio) * s;
    auto candidate = round_half(opt < -65504 ? -65504 : opt > 65504 ? 65504 : opt);
    if (__builtin_fabs(half_value(candidate)) < 0.25 * __builtin_fabs(s)) ++candidate;
    const double t = half_value(candidate);
    const double delta = (t - s) * (d * (t + s) - 2 * c);
    return __builtin_isfinite(delta) && delta <= 0 ? candidate : initial;
}

__global__ void scale_rows(float* rec, const float* suh, float g, unsigned short* bits, unsigned m) {
    const unsigned r = blockIdx.x;
    __shared__ float alpha;
    if (threadIdx.x == 0) {
        const float v = suh[r];
        const auto h = half_bits(__fdiv_rn(v, g));
        bits[r] = h;
        const double denom = double(v) / double(g);
        alpha = denom != 0 && __builtin_isfinite(denom) && __builtin_isfinite(half_value(h))
            ? float(half_value(h) / denom) : 0.f;
    }
    __syncthreads();
    for (unsigned j = threadIdx.x; j < m; j += blockDim.x) rec[r * m + j] *= alpha;
}

// Each lane owns 16 consecutive rows of one column. Keep the two source
// matrices immutable while other blocks read their trailing rows.
__global__ void apply_transpose(const float* up, const float* qp, const float* l,
                                const float* db, float* dst, unsigned n, unsigned m) {
    const unsigned t = threadIdx.x, j = blockIdx.x * 64 + t, r = blockIdx.y * 16;
    const float* x = blockIdx.z ? qp : up;
    dst += blockIdx.z * n * m;
    __shared__ float tile[256];
    float a[16];
    #pragma unroll
    for (unsigned i = 0; i < 16; ++i) a[i] = x[(r + i) * m + j];
    for (unsigned k = r + 16; k < n; k += 16) {
        __syncthreads();
        for (unsigned p = t; p < 256; p += 64)
            tile[p] = l[(k + p / 16) * n + r + p % 16];
        __syncthreads();
        #pragma unroll 4
        for (unsigned b = 0; b < 16; ++b) {
            const float v = x[(k + b) * m + j];
            #pragma unroll
            for (unsigned i = 0; i < 16; ++i) {
                const float w = tile[b * 16 + i];
                if (w != 0) a[i] = fmaf(w, v, a[i]);
            }
        }
    }
    #pragma unroll
    for (unsigned i = 0; i < 16; ++i) {
        float s = 0;
        #pragma unroll
        for (unsigned b = i; b < 16; ++b) {
            const float w = db[(r + b) * 16 + i];
            if (w != 0) s = fmaf(w, a[b], s);
        }
        dst[(r + i) * m + j] = s;
    }
}

__global__ void finish(const float* z, const float* svh, double inv_g2, unsigned short* bits,
                       unsigned n, unsigned m) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    double c = 0, d = 0;
    for (unsigned i = j; i < n * m; i += m) {
        const double q = z[n * m + i];
        d = __builtin_fma(q, q, d);
        c = __builtin_fma(q, double(z[i]), c);
    }
    bits[j] = refit_column(c * double(svh[j]) * inv_g2, d * inv_g2, svh[j]);
}

inline void run(float* inner_g, float* rec, const float* l, const float* db,
                const float* suh, const float* svh, float g, unsigned short* suh_bits,
                unsigned short* svh_bits, unsigned n, unsigned m) {
    if (!n || n % 16 || !m || m % 64 || !(g > 0) || !__builtin_isfinite(g))
        throw std::runtime_error("Invalid STQ refit geometry or scale");
    Buffer<float> z(size_t(2) * n * m);
    stq_transform::cols(inner_g, n, m);
    stq_transform::cols(rec, n, m);
    stq_transform::rows(rec, n, m);
    scale_rows<<<n, 256>>>(rec, suh, g, suh_bits, m);
    HIP_CHECK(hipGetLastError());
    stq_transform::rows(rec, n, m);
    apply_transpose<<<dim3(m / 64, n / 16, 2), 64>>>(inner_g, rec, l, db, z.p, n, m);
    HIP_CHECK(hipGetLastError());
    finish<<<m / 64, 64>>>(z.p, svh, 1.0 / (double(g) * double(g)), svh_bits, n, m);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipStreamSynchronize(nullptr));
}
} // namespace stq_refit
