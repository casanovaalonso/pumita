#pragma once
#include "expert.hpp"
#include "record.hpp"
#include <algorithm>
#include <cmath>
#include <set>

namespace moe {
namespace detail {
constexpr uint32_t latentSize = 768, hidden = 4096, experts = 10;
static_assert(std::endian::native == std::endian::little);

inline void requireFinite(std::span<const uint32_t> words, const char* stage) {
    for (size_t i = 0; i < words.size(); ++i)
        if (!std::isfinite(std::bit_cast<float>(words[i])))
            throw std::runtime_error(std::string(stage) + ": nonfinite at " + std::to_string(i));
}

// Offsets are measured in 32-bit words.
struct Arena {
    Words words;

    uint32_t reserveWords(uint32_t count) {
        const auto start = static_cast<uint32_t>(words.size());
        words.resize(start + count, 0x7fc00000u); // unwritten outputs must fail
        return start;
    }
    uint32_t append(std::span<const uint32_t> values) {
        const auto start = static_cast<uint32_t>(words.size());
        words.insert(words.end(), values.begin(), values.end());
        return start;
    }
    uint32_t load(const Path& path, uint32_t count) {
        auto start = reserveWords(count);
        std::ifstream in(path, std::ios::binary);
        if (!in.read(reinterpret_cast<char*>(words.data() + start), count * 4) || in.peek() != EOF)
            throw std::runtime_error("Missing or wrong size: " + path.string());
        return start;
    }
};

struct Rotation {
    uint32_t m, n, a, b, signs, tmp, dst;
    Rotation(Arena& arena, const Path& root, uint32_t dim, uint32_t seed, uint32_t batch) {
        if (dim == 768 && seed == 0) { m = 64; n = 12; }
        else if (dim == 3072 && (seed == 4189132692u || seed == 530987878u)) { m = 256; n = 12; }
        else if (dim == 4096 && (seed == 0 || seed == 970585288u || seed == 1769518259u)) { m = 64; n = 64; }
        else throw std::invalid_argument("Unknown rotation dimension or seed");
        const auto path = root / (std::to_string(dim) + "_" + std::to_string(seed));
        a = arena.load(path / "A.f32.bin", m*m);
        b = arena.load(path / "B.f32.bin", n*n);
        signs = arena.load(path / "signs.f32.bin", dim);
        tmp = arena.reserveWords(dim * batch);
        dst = arena.reserveWords(dim * batch);
    }
    void run(Context& gpu, const Path& shaders, uint32_t src, uint32_t batch) const {
        for (uint32_t pass : {0u, 1u})
            gpu.dispatchGroups(shaders / "rotate.spv", (m*n + 63) / 64, batch,
                               {src, tmp, dst, a, b, signs, m, n, pass});
    }
};

inline void activation(Context& gpu, const Path& shaders, uint32_t src, uint32_t dst,
                uint32_t count, bool bf16) {
    gpu.dispatchGroups(shaders / "activate.spv", (count + 63) / 64, 1, {src, dst, count, bf16});
}

inline Words slice(const Words& data, uint32_t start, uint32_t count, const char* stage) {
    requireFinite(std::span(data).subspan(start, count), stage);
    return Words(data.begin() + start, data.begin() + start + count);
}
struct ExpertPass {
    Rotation first, second;
    uint32_t w1, act, w2;

    ExpertPass(Arena& arena, const Path& factors)
        : first(arena, factors, latentSize, 0, 1), second(arena, factors, hidden, 0, experts),
          w1(arena.reserveWords(experts * hidden)), act(arena.reserveWords(experts * hidden)),
          w2(arena.reserveWords(experts * latentSize)) {}

    void run(Context& gpu, const Path& shaders, uint32_t src, uint32_t records,
             uint32_t table, bool bf16) const {
        first.run(gpu, shaders, src, 1);
        gpu.dispatchGroups(shaders / "gemv.spv", hidden, experts,
                           {records, table, first.dst, w1, 0, bf16});
        activation(gpu, shaders, w1, act, experts * hidden, bf16);
        second.run(gpu, shaders, act, experts);
        gpu.dispatchGroups(shaders / "gemv.spv", latentSize, experts,
                           {records, table, second.dst, w2, 1, bf16});
    }

    ExpertStages read(const Words& result) const {
        return {slice(result, w1, experts * hidden, "W1"), slice(result, act, experts * hidden, "activation"),
                slice(result, w2, experts * latentSize, "W2")};
    }
};
}
}
