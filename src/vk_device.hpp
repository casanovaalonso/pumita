#pragma once

#include <atomic>
#include <cstdint>
#include <string>
#include <optional>

#include <vulkan/vulkan_raii.hpp>

struct Gpu {
    explicit Gpu(const std::string& name, bool streaming = false, bool verbose = true, bool requireQwen = false);
    std::optional<uint64_t> availableBytes(uint32_t heap) const;
    uint32_t transferFamily = 0, transferBits = 0;
    void checkValidation() const;

private:
    std::atomic_bool validationFailed{false};
    vk::raii::Context context;
    vk::raii::Instance instance{nullptr};
    vk::raii::DebugUtilsMessengerEXT messenger{nullptr};

public:
    vk::raii::PhysicalDevice physical{nullptr};
    vk::raii::Device device{nullptr};
    uint32_t family = 0;
    uint32_t timestampBits = 0;
};
