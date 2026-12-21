#pragma once
#include "vk_context.hpp"
#include <array>

namespace moe {
using Words = std::vector<uint32_t>;
using Path = std::filesystem::path;
using ExpertIds = std::array<uint32_t, 10>;

// FP32 words at the API boundary, including widened BF16 values.
struct ExpertStages {
    Words w1, activation, w2; // contiguous in router order
};

Words rotate(Context&, const Path& shaders, const Path& factors, uint32_t seed,
             std::span<const uint32_t> input);
Words activate(Context&, const Path& shaders, std::span<const uint32_t> input, bool bf16);
ExpertStages runExperts(Context&, const Path& shaders, const Path& factors, const Path& data,
                        const ExpertIds&, std::span<const uint32_t> latent, bool bf16);
}
