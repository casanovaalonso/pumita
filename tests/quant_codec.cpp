#include "quant_amd/quant.h"
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); return 1; } } while (false)

int main(int argc, char** argv) {
    CHECK(argc == 2);
    static float levels[4096]{};
    for (int i = 0; i < 4096; ++i) levels[i] = static_cast<float>(i + 1);
    qa_config cfg{sizeof(qa_config), QA_VERSION, levels, 4096, 4096};
    qa_context* ctx = nullptr;
    CHECK(qa_create(&cfg, &ctx) == QA_OK && ctx);
    std::unique_ptr<qa_context, decltype(&qa_destroy)> owner(ctx, qa_destroy);
    levels[0] = 0;
    qa_codes codes[2]{};
    uint8_t bytes[36]{};
    qa_decoded out[2]{};
    qa_job pack{sizeof(qa_job), QA_VERSION, QA_PACK, 0, 1, 128, codes, sizeof codes, bytes, sizeof bytes};
    qa_job decode{sizeof(qa_job), QA_VERSION, QA_DECODE, 0, 1, 128, bytes, sizeof bytes, out, sizeof out};
    float x[128]{}, y[128]{};
    qa_job h{sizeof(qa_job), QA_VERSION, QA_H64, 0, 1, 128, x, sizeof x, y, sizeof y};
    if (std::strcmp(argv[1], "roundtrip") == 0) {
        codes[0].scale_bits = codes[1].scale_bits = 1;
        std::memset(bytes, 255, sizeof bytes);
        CHECK(qa_quantize(ctx, &pack) == QA_OK);
        for (int i = 0; i < 36; ++i) CHECK(bytes[i] == (i % 18 == 0 ? 1 : 0));
        codes[0].scale_bits = 0x3c00;
        codes[1].scale_bits = 1;
        for (int i = 0; i < 64; ++i) codes[0].symbols[i] = static_cast<uint8_t>(i % 4);
        codes[1].symbols[4] = 2;
        CHECK(qa_quantize(ctx, &pack) == QA_OK);
        CHECK(bytes[0] == 0 && bytes[1] == 0x3c && bytes[18] == 1 && bytes[19] == 0);
        for (int i = 0; i < 16; ++i) CHECK(bytes[i+2] == 0xe4 && bytes[i+20] == (i == 1 ? 2 : 0));
        CHECK(qa_quantize(ctx, &decode) == QA_OK);
        CHECK(out[0].states[63] == 0xb1b && out[0].values[63] == 2844);
        CHECK(out[1].states[0] == 0 && out[1].values[0] == 0x1p-24f);
        CHECK(out[1].states[4] == 2 && out[1].states[9] == 2048 && out[1].states[10] == 0);
        bytes[18] = 255;
        bytes[19] = 0x7b;
        CHECK(qa_quantize(ctx, &decode) == QA_OK && out[1].values[0] == 65504);
        x[0] = 1;
        CHECK(qa_quantize(ctx, &h) == QA_OK);
        for (int i = 0; i < 128; ++i) CHECK(y[i] == (i < 64 ? 0.125f : 0.f));
        std::memset(bytes, 0, sizeof bytes);
        bytes[1] = 0x3c;
        bytes[18] = 1;
        decode.operation = QA_INVERSE;
        decode.output = y;
        decode.output_bytes = sizeof y;
        CHECK(qa_quantize(ctx, &decode) == QA_OK && y[0] == 8);
        CHECK(y[1] == 0x1p-21f);
        for (int i = 2; i < 128; ++i) CHECK(y[i] == 0);
        return 0;
    }
    CHECK(std::strcmp(argv[1], "invalid") == 0);
    decode.cols = 64;
    decode.output_bytes = sizeof out[0];
    decode.input_bytes = 17;
    CHECK(qa_quantize(ctx, &decode) == QA_SIZE);
    decode.input_bytes = 18;
    CHECK(qa_quantize(ctx, &decode) == QA_INVALID);
    bytes[0] = 1;
    CHECK(qa_quantize(ctx, &decode) == QA_OK);
    bytes[1] = 0x7c;
    CHECK(qa_quantize(ctx, &decode) == QA_NONFINITE);
    codes[0].scale_bits = codes[1].scale_bits = 1;
    codes[1].symbols[63] = 4;
    CHECK(qa_quantize(ctx, &pack) == QA_INVALID);
    CHECK(qa_quantize(nullptr, &pack) == QA_INVALID && qa_quantize(ctx, nullptr) == QA_INVALID);
    x[1] = std::numeric_limits<float>::infinity();
    CHECK(qa_quantize(ctx, &h) == QA_NONFINITE);
    h.output = x;
    CHECK(qa_quantize(ctx, &h) == QA_INVALID);
    h.output = y;
    h.cols = 65;
    CHECK(qa_quantize(ctx, &h) == QA_SIZE);
    h.cols = 128;
    h.rows = UINT64_MAX;
    CHECK(qa_quantize(ctx, &h) == QA_SIZE);
    h.rows = 8;
    h.input_bytes = h.output_bytes = 4096;
    CHECK(qa_quantize(ctx, &h) == QA_LIMIT);
    ++h.version;
    CHECK(qa_quantize(ctx, &h) == QA_ABI);
    ++cfg.size;
    CHECK(qa_create(&cfg, &ctx) == QA_ABI && !ctx);
    --cfg.size;
    levels[1] = std::numeric_limits<float>::quiet_NaN();
    CHECK(qa_create(&cfg, &ctx) == QA_NONFINITE && !ctx);
    qa_destroy(nullptr);
    return 0;
}
