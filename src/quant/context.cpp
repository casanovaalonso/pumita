#include "codec.hpp"
#include <cmath>
#include <memory>

static_assert(sizeof(qa_config) == 32 && sizeof(qa_job) == 64);
static_assert(sizeof(qa_codes) == 66 && sizeof(qa_decoded) == 388);

qa_status qa_create(const qa_config* cfg, qa_context** out) try {
    if (!out) return QA_INVALID;
    *out = nullptr;
    if (!cfg) return QA_INVALID;
    if (cfg->size != sizeof *cfg || cfg->version != QA_VERSION) return QA_ABI;
    if (!cfg->table || !cfg->max_bytes) return QA_INVALID;
    if (cfg->table_count != 4096) return QA_SIZE;
    auto ctx = std::make_unique<qa_context>();
    ctx->limit = cfg->max_bytes;
    for (size_t i = 0; i < ctx->levels.size(); ++i) {
        const float value = cfg->table[i];
        if (!std::isfinite(value)) return QA_NONFINITE;
        ctx->levels[i] = value;
    }
    *out = ctx.release();
    return QA_OK;
} catch (const std::bad_alloc&) {
    return QA_MEMORY;
} catch (...) {
    return QA_INTERNAL;
}

qa_status qa_quantize(qa_context* ctx, const qa_job* job) try {
    if (!ctx || !job) return QA_INVALID;
    if (job->size != sizeof *job || job->version != QA_VERSION) return QA_ABI;
    if (job->reserved) return QA_INVALID;
    const auto copy = *job;
    return run_codec(*ctx, copy);
} catch (...) {
    return QA_INTERNAL;
}

void qa_destroy(qa_context* ctx) {
    delete ctx;
}
