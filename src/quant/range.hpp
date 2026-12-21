#pragma once
#include <cstdint>

namespace quant_amd {
constexpr bool fits(uint64_t capacity, uint64_t offset, uint64_t bytes) noexcept {
    return offset <= capacity && bytes <= capacity - offset;
}
}
