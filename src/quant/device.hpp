#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace quant_amd {

struct ShaderRequirements {
    std::string_view name;
    unsigned invocations, shared;
};

inline constexpr ShaderRequirements shaders[] = {
    {"engine_h64", 64, 64 * 4},
    {"engine_ldlq", 128, 128 * 4},
    {"ldlq_step", 64, 64 * 4},
    {"trellis_encode", 64, 4096 * 4},
    {"trellis_viterbi", 256, (2048 + 4096 + 256) * 4},
};

struct Adapter {
    std::string name, uuid, luid, pci, driver;
    std::vector<std::string> extensions;
    std::optional<uint64_t> budget;
    bool discrete{}, timeline{}, hostReset{}, dynamic{};
    uint32_t api{}, family{}, timestampBits{};
    uint32_t invocations{}, groupX{}, shared{}, stage{}, set{}, push{}, range{};

    bool supports(ShaderRequirements shader) const {
        return invocations >= shader.invocations && groupX >= shader.invocations &&
               shared >= shader.shared;
    }
    std::string apiString() const;
    bool ready(bool streaming, bool requireQwen) const;
};

std::vector<Adapter> inventory();

} // namespace quant_amd
