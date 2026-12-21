#include "codec.hpp"
#include "range.hpp"
#include <cmath>
#include <cstring>

namespace {
using Vector = std::array<float, 64>;

qa_status check_scale(uint16_t bits) {
    if ((bits & 0x7c00) == 0x7c00) return QA_NONFINITE;
    return bits && bits < 0x7c00 ? QA_OK : QA_INVALID;
}

float scale_value(uint16_t bits) {
    const int exponent = bits >> 10;
    const int mantissa = bits & 1023;
    return exponent ? std::ldexp(static_cast<float>(1024 + mantissa), exponent - 25)
                    : std::ldexp(static_cast<float>(mantissa), -24);
}

float sign(uint64_t index) {
    const uint32_t j = static_cast<uint32_t>(index) + 1u;
    return ((j * 2654435761u) ^ (j * j * 2246822519u)) >> 31 ? -1.f : 1.f;
}

void hadamard(Vector& v) {
    for (size_t step = 1; step < 64; step *= 2) {
        for (size_t i = 0; i < 64; i += 2 * step) {
            for (size_t j = i; j < i + step; ++j) {
                const float a = v[j], b = v[j + step];
                v[j] = a + b;
                v[j + step] = a - b;
            }
        }
    }
}

qa_status pack(const qa_codes& c, uint8_t* dst) {
    if (auto error = check_scale(c.scale_bits)) return error;
    dst[0] = static_cast<uint8_t>(c.scale_bits);
    dst[1] = static_cast<uint8_t>(c.scale_bits >> 8);
    std::memset(dst + 2, 0, 16);
    for (unsigned i = 0; i < 64; ++i) {
        if (c.symbols[i] > 3) return QA_INVALID;
        dst[2 + i/4] |= static_cast<uint8_t>(c.symbols[i] << (2 * (i % 4)));
    }
    return QA_OK;
}

qa_status transform(const qa_context& ctx, const qa_job& job, uint64_t block) {
    const uint64_t groups = job.cols / 64;
    const uint64_t group = block % groups;
    const uint64_t base = (block / groups) * job.cols;
    Vector v{};
    float factor = 0.125f;
    if (job.operation == QA_H64) {
        const auto* src = static_cast<const float*>(job.input);
        for (size_t i = 0; i < 64; ++i) {
            const auto idx = i * groups + group;
            v[i] = src[base + idx] * sign(idx);
            if (!std::isfinite(v[i])) return QA_NONFINITE;
        }
    } else {
        const auto* src = static_cast<const uint8_t*>(job.input) + block * 18;
        qa_decoded d{};
        d.scale_bits = static_cast<uint16_t>(src[0] | (src[1] << 8));
        if (auto error = check_scale(d.scale_bits)) return error;
        const float scale = scale_value(d.scale_bits);
        unsigned state = 0;
        for (size_t i = 0; i < 64; ++i) {
            const unsigned symbol = (src[2 + i/4] >> (2 * (i % 4))) & 3u;
            state = ((state << 2) | symbol) & 4095u;
            v[i] = ctx.levels[state];
            if (job.operation == QA_DECODE) {
                d.states[i] = static_cast<uint16_t>(state);
                d.values[i] = v[i] * scale;
                if (!std::isfinite(d.values[i])) return QA_NONFINITE;
            }
        }
        if (job.operation == QA_DECODE) {
            static_cast<qa_decoded*>(job.output)[block] = d;
            return QA_OK;
        }
        factor *= scale;
    }
    hadamard(v);
    auto* dst = static_cast<float*>(job.output);
    for (size_t i = 0; i < 64; ++i) {
        const auto idx = i * groups + group;
        const float value = v[i] * factor;
        if (!std::isfinite(value)) return QA_NONFINITE;
        if (job.operation == QA_H64) dst[block * 64 + i] = value;
        else dst[base + idx] = value * sign(idx);
    }
    return QA_OK;
}
}

qa_status run_codec(const qa_context& ctx, const qa_job& job) {
    if (!job.rows || !job.cols || job.cols % 64 || job.rows > UINT64_MAX / job.cols)
        return QA_SIZE;
    const uint64_t blocks = job.rows * job.cols / 64;
    uint64_t in = 18, out = sizeof(Vector);
    size_t input_align = 1, output_align = alignof(float);
    switch (job.operation) {
    case QA_PACK:
        in = sizeof(qa_codes);
        input_align = alignof(qa_codes);
        out = 18;
        output_align = 1;
        break;
    case QA_DECODE:
        out = sizeof(qa_decoded);
        output_align = alignof(qa_decoded);
        break;
    case QA_H64:
        in = sizeof(Vector);
        input_align = alignof(float);
        break;
    case QA_INVERSE:
        break;
    default:
        return QA_INVALID;
    }
    if (blocks > PTRDIFF_MAX / in || blocks > PTRDIFF_MAX / out ||
        blocks * in != job.input_bytes || blocks * out != job.output_bytes) return QA_SIZE;
    if (!quant_amd::fits(ctx.limit, job.input_bytes, job.output_bytes)) return QA_LIMIT;
    const auto a = reinterpret_cast<uintptr_t>(job.input);
    const auto b = reinterpret_cast<uintptr_t>(job.output);
    if (!a || !b || a % input_align || b % output_align ||
        !quant_amd::fits(UINTPTR_MAX, a, job.input_bytes) ||
        !quant_amd::fits(UINTPTR_MAX, b, job.output_bytes) ||
        (a < b + job.output_bytes && b < a + job.input_bytes)) return QA_INVALID;
    for (uint64_t block = 0; block < blocks; ++block) {
        const auto status = job.operation == QA_PACK
            ? pack(static_cast<const qa_codes*>(job.input)[block],
                   static_cast<uint8_t*>(job.output) + block * 18)
            : transform(ctx, job, block);
        if (status != QA_OK) return status;
    }
    return QA_OK;
}
