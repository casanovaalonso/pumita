#pragma once
// Adapted from Sushi src/bento/codecs/quantize.zig (globalScale v2).
// See sushi_pair.hpp for the MIT notice and source revision.
#include <cmath>

namespace stq_scale {
// Both supported shapes have 128 x 32 tiles (or its transpose).
// The width-3 diagonal has stride 3, so every selected offset is zero.
constexpr unsigned total = 128 * 32, diag = 128, side = diag * 3 / 16;
constexpr unsigned samples = diag + 2 * side;

static __global__ void energies(const float* inner, unsigned cols, double* scores,
                                unsigned* coords) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned tn = cols / 16, tr = i / tn, tc = i % tn;
    if (tr % 32 == tc % 32) {
        coords[tn == 128 ? tc : tr] = i;
        scores[i] = -1.0; // excluded from both extreme sets
        return;
    }
    const float* tile = inner + tr * 16 * cols + tc * 16;
    double sum = 0;
    for (unsigned r = 0; r < 16; ++r) {
        double row = 0;
        for (unsigned c = 0; c < 16; ++c) {
            const double x = tile[r * cols + c];
            row = __builtin_fma(x, x, row);
        }
        sum += row;
    }
    scores[i] = __builtin_isnan(sum) ? __builtin_huge_val() : sum;
}

// Rank by descending energy then ascending flat index. Reverse both keys
// for the lower tail so the two sets stay disjoint even for constant tiles.
static __global__ void extremes(const double* scores, unsigned* coords) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const double s = scores[i];
    if (s < 0) return;
    unsigned above = 0, below = 0;
    for (unsigned j = 0; j < total; ++j) {
        const double t = scores[j];
        above += t > s || (t == s && j < i);
        below += (t >= 0 && t < s) || (t == s && j > i);
        if (above >= side && below >= side) return;
    }
    if (above < side) coords[diag + above] = i;
    if (below < side) coords[diag + side + below] = i;
}

static __global__ void gather(const float* inner, unsigned cols, const unsigned* coords,
                              float* tiles) {
    const unsigned t = coords[blockIdx.x], k = threadIdx.x, tn = cols / 16;
    tiles[blockIdx.x * 256 + k] =
        inner[(t / tn * 16 + k / 16) * cols + (t % tn) * 16 + k % 16];
}

static __global__ void scale_tiles(const float* tiles, float* input, float g, unsigned stride) {
    input[blockIdx.x * 256 + threadIdx.x] = tiles[blockIdx.x * stride * 256 + threadIdx.x] * g;
}

static __global__ void errors(const float* tiles, const float* rec, double* sse,
                              float g, unsigned stride) {
    const unsigned t = blockIdx.x;
    const unsigned k = threadIdx.x;
    const float d = rec[t * 256 + k] / g - tiles[t * stride * 256 + k];
    __shared__ float squared[256];
    squared[k] = d * d;
    __syncthreads();
    if (k == 0) {
        double sum = 0;
        for (float v : squared) sum += v;
        sse[t] = sum;
    }
}

inline float vertex(const float* x, const double* y, unsigned best) {
    const float fallback = x[best];
    if (!best || best == 4) return fallback;
    const double x0 = x[best - 1], x1 = x[best], x2 = x[best + 1];
    const double y0 = y[best - 1], y1 = y[best], y2 = y[best + 1];
    const double h1 = x1 - x0, h2 = x2 - x1;
    if (h1 <= 1e-9 || h2 <= 1e-9 || !std::isfinite(y0) ||
        !std::isfinite(y1) || !std::isfinite(y2)) return fallback;
    double model, xv;
    if (std::abs(h1 - h2) <= 1e-5) {
        const double denom = y0 - 2.0 * y1 + y2;
        if (!(denom > 0)) return fallback;
        const double offset = std::fmax(-0.5, std::fmin(0.5, 0.5 * (y0 - y2) / denom));
        model = y1 + 0.5 * (y2 - y0) * offset + 0.5 * denom * offset * offset;
        xv = x1 + offset * h1;
    } else {
        const double d01 = (y1 - y0) / h1, d12 = (y2 - y1) / h2;
        const double a = (d12 - d01) / (h1 + h2);
        const double b = d01 - a * (x0 + x1);
        if (!(a > 0) || !std::isfinite(a) || !std::isfinite(b)) return fallback;
        xv = std::fmax(x0, std::fmin(x2, -b / (2.0 * a)));
        model = y1 + (2.0 * a * x1 + b) * (xv - x1) + a * (xv - x1) * (xv - x1);
    }
    const float cand = float(std::fmax(double(0.01f), xv));
    return std::isfinite(model) && model <= y1 && std::isfinite(cand) ? cand : fallback;
}

template<class Search>
inline float run(const float* inner, unsigned n, unsigned m, Search& search) {
    if (!inner || !((n == 512 && m == 2048) || (n == 2048 && m == 512)))
        throw std::runtime_error("Unsupported Sushi global scale input");
    Buffer<double> scores(total);
    Buffer<unsigned> coords(samples);
    Buffer<float> tiles(samples * 256), input(samples * 256), rec(samples * 256);
    energies<<<total / 128, 128>>>(inner, m, scores.p, coords.p);
    HIP_CHECK(hipGetLastError());
    extremes<<<total / 128, 128>>>(scores.p, coords.p);
    HIP_CHECK(hipGetLastError());
    gather<<<samples, 256>>>(inner, m, coords.p, tiles.p);
    HIP_CHECK(hipGetLastError());

    auto score = [&](float g, unsigned stride) {
        const unsigned count = (samples + stride - 1) / stride;
        scale_tiles<<<count, 256>>>(tiles.p, input.p, g, stride);
        HIP_CHECK(hipGetLastError());
        search(input.p, rec.p, count);
        HIP_CHECK(hipGetLastError());
        errors<<<count, 256>>>(tiles.p, rec.p, scores.p, g, stride);
        HIP_CHECK(hipGetLastError());
        double sse[samples];
        HIP_CHECK(hipMemcpy(sse, scores.p, count * sizeof(double), hipMemcpyDeviceToHost));
        double sum = 0;
        for (unsigned i = 0; i < count; ++i) sum += sse[i];
        return sum / (count * 256);
    };
    auto better = [](double a, double b) {
        return std::isfinite(a) && (!std::isfinite(b) || a < b);
    };
    float center = 0.1f;
    double best_mse = score(center, 3);
    for (unsigned i = 1; i < 10; ++i) {
        const float g = 0.1f + 0.2f * float(i);
        const double mse = score(g, 3);
        if (better(mse, best_mse)) {
            center = g;
            best_mse = mse;
        }
    }
    float fine[5];
    double y[5];
    unsigned best = 0;
    for (unsigned i = 0; i < 5; ++i) {
        fine[i] = std::fmax(0.01f, center + 0.075f * (float(i) - 2.0f));
        y[i] = score(fine[i], 1);
        if (better(y[i], y[best])) best = i;
    }
    const float candidate = vertex(fine, y, best);
    if (candidate != fine[best]) {
        const double mse = score(candidate, 1);
        if (std::isfinite(mse) && (!std::isfinite(y[best]) || mse <= y[best])) return candidate;
    }
    return fine[best];
}
} // namespace stq_scale
