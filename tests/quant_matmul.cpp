// P03. Exercise the reader's Vulkan op directly, without scheduler fallback.
#include "ggml-cpp.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {
bool close_enough(float value, double expected) {
    return std::isfinite(value) && std::abs(value - expected) <= 2e-6 * (1 + std::abs(expected));
}

bool check_matrix(ggml_backend_t backend, size_t rows, size_t cols, std::mt19937& rng, bool zero = false) {
    ggml_context_ptr ctx(ggml_init({8u << 20, nullptr, true}));
    if (!ctx) return false;
    auto* w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_TRELLIS2, cols, rows);
    auto* x = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, cols);
    auto* y = ggml_mul_mat(ctx.get(), w, x);
    auto* graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, y);
    const bool supported = ggml_backend_supports_op(backend, y);
    if (cols == 64) return !supported; // A single, unpaired block must be rejected.
    if (!supported) return false;
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    const size_t stride = cols / 64 * 18;
    std::vector<uint8_t> data(rows * stride);
    std::vector<float> input(cols), result(rows), weights(cols);
    if (!buf || ggml_nbytes(w) != data.size() || ggml_nbytes(y) != rows * sizeof(float)) return false;
    for (auto& byte : data) byte = static_cast<uint8_t>(rng());
    for (size_t j = 0; j < data.size(); j += 18) {
        data[j] = 0;
        data[j+1] = (j / 18) % 2 ? 0x24 : 0x20; // positive scales 2^-6 and 2^-7
    }
    if (!zero)
        for (auto& v : input) v = (int(rng() % 129) - 64) / 4096.f;
    ggml_backend_tensor_set(w, data.data(), 0, data.size());
    ggml_backend_tensor_set(x, input.data(), 0, input.size() * sizeof(float));
    const auto start = std::chrono::steady_clock::now();
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return false;
    ggml_backend_tensor_get(y, result.data(), 0, result.size() * sizeof(float));
    const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start);
    const auto* traits = ggml_get_type_traits(GGML_TYPE_TRELLIS2);
    if (!traits || !traits->to_float) return false;
    double worst = 0;
    for (size_t r = 0; r < rows; ++r) {
        traits->to_float(data.data() + r * stride, weights.data(), static_cast<int64_t>(cols));
        double dot = 0;
        for (size_t j = 0; j < cols; ++j) dot += double(weights[j]) * input[j];
        if (!close_enough(result[r], dot) || (zero && result[r] != 0)) {
            std::fprintf(stderr, "row %zu of %zu x %zu: %.9g vs %.12g\n", r, rows, cols, result[r], dot);
            return false;
        }
        worst = std::max(worst, std::abs(result[r] - dot));
    }
    std::printf("ggml Vulkan %zu x %zu max_abs=%.9g dispatch_read_ms=%.3f\n", rows, cols, worst, ms.count());
    return true;
}
}

int check_matmul(ggml_backend_dev_t device) {
    ggml_backend_ptr backend(ggml_backend_dev_init(device, nullptr));
    if (!backend || close_enough(0.001f, 0.)) return 1;
    std::mt19937 rng(42);
    if (!check_matrix(backend.get(), 1, 64, rng) || !check_matrix(backend.get(), 1, 128, rng, true))
        return 1;
    // The pinned reader dispatches pairs of 64-weight blocks. Exercise odd row tails.
    for (size_t rows : {1u, 63u, 64u, 65u, 129u, 4095u, 4096u, 4097u})
        if (!check_matrix(backend.get(), rows, 128, rng)) return 1;
    for (size_t cols : {4096u, 12288u})
        if (!check_matrix(backend.get(), 65, cols, rng)) return 1;
    return 0;
}
