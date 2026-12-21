#pragma once

#include "llama-cpp.h"
#include "ggml-backend.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>

namespace {
struct Backend {
    Backend() { llama_backend_init(); ggml_backend_load_all(); }
    ~Backend() { llama_backend_free(); }
    Backend(const Backend &) = delete;
    Backend & operator=(const Backend &) = delete;
};

ggml_backend_dev_t select_vulkan(std::string_view requested, bool list, std::string_view expected = {}) {
    auto reg = ggml_backend_reg_by_name("Vulkan");
    const size_t count = reg ? ggml_backend_reg_dev_count(reg) : 0;
    using QueryLuid = bool (*)(size_t, uint8_t*);
    auto query = reg ? reinterpret_cast<QueryLuid>(
        ggml_backend_reg_get_proc_address(reg, "quant_amd_vk_luid_v1")) : nullptr;
    ggml_backend_dev_t selected = nullptr;
    if (list) std::cout << "{\"devices\":[";
    for (size_t i = 0; i < count; ++i) {
        auto device = ggml_backend_reg_dev_get(reg, i);
        ggml_backend_dev_props props{};
        ggml_backend_dev_get_props(device, &props);
        std::array<uint8_t, 8> id{};
        std::ostringstream luid;
        if (query && query(i, id.data()) && std::any_of(id.begin(), id.end(), [](auto b) { return b != 0; })) {
            luid << std::hex << std::setfill('0');
            for (auto byte : id) luid << std::setw(2) << unsigned(byte);
        }
        if (list) {
            // The pinned Vulkan backend emits Vulkan<index> and PCI domain:bus:device.function.
            if (i) std::cout << ',';
            std::cout << "{\"name\":" << std::quoted(props.name) << ",\"pci\":";
            if (props.device_id) std::cout << std::quoted(props.device_id);
            else std::cout << "null";
            std::cout << ",\"luid\":";
            if (!luid.str().empty()) std::cout << std::quoted(luid.str());
            else std::cout << "null";
            std::cout << '}';
        } else if (requested.empty() ? props.type == GGML_BACKEND_DEVICE_TYPE_GPU
                                     : requested == props.name) {
            if (selected) return nullptr;
            if (!expected.empty() && (luid.str().empty() || expected != "luid:" + luid.str()) &&
                (!props.device_id || expected != std::string("pci:") + props.device_id)) return nullptr;
            selected = device;
        }
    }
    if (list) std::cout << "]}\n";
    return selected;
}
} // namespace
