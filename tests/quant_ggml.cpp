// Compare the CPU inverse against the actual reader, including every valid scale.
#include "quant_amd/quant.h"
#include "ggml.h"
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

namespace {
constexpr float levels[] = {
#include "trellis2-table.inc"
};
static_assert(sizeof(levels) == 4096 * sizeof(float));
static_assert(GGML_TYPE_TRELLIS2 == 142);
}

int main() {
    const auto* reader = ggml_get_type_traits(GGML_TYPE_TRELLIS2);
    if (!reader || !reader->to_float || reader->blck_size != 64 || reader->type_size != 18 ||
        !reader->type_name || std::strcmp(reader->type_name, "trellis2") != 0) {
        std::fputs("Incompatible Trellis2 reader\n", stderr);
        return 1;
    }
    const qa_config cfg{sizeof(qa_config), QA_VERSION, levels, 4096, UINT64_MAX};
    qa_context* ctx = nullptr;
    if (qa_create(&cfg, &ctx) != QA_OK || !ctx) return 1;
    std::unique_ptr<qa_context, decltype(&qa_destroy)> owner(ctx, qa_destroy);
    std::mt19937 rng(746);
    constexpr size_t rows = 255;
    for (size_t groups : {1u, 3u, 64u, 127u}) {
        const size_t cols = 64 * groups;
        std::vector<uint8_t> blocks(rows * groups * 18);
        for (auto& byte : blocks) byte = static_cast<uint8_t>(rng());
        for (size_t b = 0; b < rows * groups; ++b) {
            const auto scale = b % 0x7bff + 1;
            blocks[18*b] = static_cast<uint8_t>(scale);
            blocks[18*b+1] = static_cast<uint8_t>(scale >> 8);
        }
        std::vector<float> output(rows * cols), expected(cols);
        const qa_job job{sizeof(qa_job), QA_VERSION, QA_INVERSE, 0, rows, cols,
                         blocks.data(), blocks.size(), output.data(), output.size() * sizeof(float)};
        if (qa_quantize(ctx, &job) != QA_OK) return 1;
        for (size_t row = 0; row < rows; ++row) {
            reader->to_float(blocks.data() + row * groups * 18, expected.data(), static_cast<int64_t>(cols));
            if (std::memcmp(expected.data(), output.data() + row * cols, cols * sizeof(float))) {
                std::fprintf(stderr, "Inverse mismatch at width %zu, row %zu\n", cols, row);
                return 1;
            }
        }
    }
    return 0;
}
