#pragma once

#include <ggml.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <istream>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <vector>

namespace quant_amd {

// Both streams are positioned at the tensor payload. The GGUF layer owns
// eligibility, file extents, padding and rollback of any partial output.
inline uint64_t stream_q8_0(std::istream& source, std::ostream& output,
                            uint64_t rows, uint64_t cols) {
    static_assert(std::endian::native == std::endian::little);
    static_assert(sizeof(ggml_bf16_t) == 2);
    constexpr uint64_t block = 32, encoded = 34, tile = 4096;
    constexpr uint64_t limit = (std::numeric_limits<int64_t>::max)();
    if (!rows || !cols || cols % block || rows > limit / sizeof(ggml_bf16_t) / cols) {
        throw std::invalid_argument("invalid BF16 matrix for Q8_0");
    }
    if (ggml_blck_size(GGML_TYPE_Q8_0) != block || ggml_type_size(GGML_TYPE_Q8_0) != encoded) {
        throw std::runtime_error("incompatible ggml Q8_0 layout");
    }

    // One whole number of blocks per call, even on the last tile of a row.
    const uint64_t capacity = (std::min)(cols, tile);
    std::vector<ggml_bf16_t> bf(capacity);
    std::vector<float> fp(capacity);
    std::vector<uint16_t> dst(capacity / block * (encoded / 2));
    for (uint64_t row = 0; row < rows; ++row) {
        for (uint64_t offset = 0; offset < cols; offset += capacity) {
            const uint64_t n = (std::min)(capacity, cols - offset);
            const auto count = static_cast<std::streamsize>(n * sizeof(ggml_bf16_t));
            if (!source.read(reinterpret_cast<char*>(bf.data()), count)) {
                throw std::runtime_error("truncated BF16 tensor or read error");
            }
            // The pinned implementation casts roundf(x * (1/d)) to int8_t.
            // Reject invalid inputs and unsafe reciprocals before that cast.
            for (uint64_t start = 0; start < n; start += block) {
                unsigned peak = 0;
                for (uint64_t i = start; i < start + block; ++i) {
                    peak = (std::max)(peak, bf[i].bits & 0x7fffu);
                }
                if (peak >= 0x7f80u) throw std::domain_error("nonfinite BF16 input");
                if (peak) {
                    const float scale = ggml_bf16_to_fp32({static_cast<uint16_t>(peak)}) / 127.f;
                    if (!(scale > 0) || !std::isfinite(1.f / scale)) {
                        throw std::domain_error("Q8_0 reciprocal scale overflow");
                    }
                }
            }

            const auto width = static_cast<int64_t>(n);
            ggml_bf16_to_fp32_row(bf.data(), fp.data(), width);
            const auto size = ggml_quantize_chunk(GGML_TYPE_Q8_0, fp.data(), dst.data(),
                                                  0, 1, width, nullptr);
            if (size != n / block * encoded) throw std::runtime_error("wrong Q8_0 byte count");
            if (!ggml_validate_row_data(GGML_TYPE_Q8_0, dst.data(), size)) {
                throw std::domain_error("invalid Q8_0 output scale");
            }
            if (!output.write(reinterpret_cast<const char*>(dst.data()),
                              static_cast<std::streamsize>(size))) {
                throw std::runtime_error("Q8_0 write error");
            }
        }
    }
    return rows * (cols / block) * encoded;
}

} // namespace quant_amd
