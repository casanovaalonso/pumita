#pragma once

#include <ggml.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <istream>
#include <ostream>
#include <stdexcept>
#include <vector>

namespace quant_amd {

// Stream a contiguous run of complete BF16 rows. The caller validates the
// tensor name, full dimensions, promotion mask and remaining file extent.
// A failed write or a later bad row requires discarding the staged artifact.
inline uint64_t stream_ffn(std::istream& source, std::ostream& output,
                           uint64_t rows, uint64_t cols, ggml_type target) {
    static_assert(std::endian::native == std::endian::little && sizeof(ggml_bf16_t) == 2);
    if (target != GGML_TYPE_Q4_0)
        throw std::invalid_argument("unsupported FFN target: only fixed Q4_0 promotions are implemented");
    if (!rows || !((cols == 4096 && rows <= 12288) || (cols == 12288 && rows <= 4096)))
        throw std::invalid_argument("expected complete Qwen3-8B FFN rows");
    constexpr size_t block = 32, encoded = 18;
    if (ggml_blck_size(target) != block || ggml_type_size(target) != encoded)
        throw std::runtime_error("incompatible ggml Q4_0 layout");

    const auto width = static_cast<int64_t>(cols);
    const auto row_bytes = cols / block * encoded;
    std::vector<ggml_bf16_t> bf(cols);
    std::vector<float> fp(cols);
    std::vector<uint16_t> packed(row_bytes / 2);
    for (uint64_t row = 0; row < rows; ++row) {
        if (!source.read(reinterpret_cast<char*>(bf.data()),
                         static_cast<std::streamsize>(cols * sizeof(ggml_bf16_t))))
            throw std::runtime_error("truncated BF16 FFN row or read error");

        // ggml converts x * reciprocal + 8.5 to int8_t. Reject nonfinite
        // operands before that cast. Signed zero is valid in Q4_0.
        for (size_t start = 0; start < cols; start += block) {
            unsigned peak = 0;
            for (size_t i = start; i < start + block; ++i)
                peak = (std::max)(peak, bf[i].bits & 0x7fffu);
            if (peak >= 0x7f80u) throw std::domain_error("nonfinite BF16 FFN input");
            if (!peak) continue;
            const float scale = ggml_bf16_to_fp32({static_cast<uint16_t>(peak)}) / 8.f;
            if (!(scale > 0) || !std::isfinite(1.f / scale) || ggml_fp32_to_fp16(scale) >= 0x7c00u)
                throw std::domain_error("Q4_0 scale outside representable range");
        }

        ggml_bf16_to_fp32_row(bf.data(), fp.data(), width);
        const auto written = ggml_quantize_chunk(target, fp.data(), packed.data(), 0, 1, width, nullptr);
        if (written != row_bytes || !ggml_validate_row_data(target, packed.data(), written))
            throw std::runtime_error("invalid ggml Q4_0 row");
        if (!output.write(reinterpret_cast<const char*>(packed.data()),
                          static_cast<std::streamsize>(written)))
            throw std::runtime_error("Q4_0 FFN write error");
    }
    return rows * row_bytes;
}

} // namespace quant_amd
