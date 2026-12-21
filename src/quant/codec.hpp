#pragma once
#include "quant_amd/quant.h"
#include <array>

struct qa_context {
    std::array<float, 4096> levels;
    uint64_t limit;
};
qa_status run_codec(const qa_context&, const qa_job&);
