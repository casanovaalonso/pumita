#pragma once
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

struct DeviceNotFound : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// The push constant counts logical invocations (default: all buffer words).
// Shaders use a local size of 64 along X and guard the final partial group.
class Context {
public:
    explicit Context(const std::string& deviceName);
    ~Context();
    std::string deviceName() const;
    bool isDiscrete() const;
    void upload(std::span<const uint32_t> data);
    // Offsets and lengths in uint32 words. Record storage is transfer-only.
    void update(uint32_t offset, std::span<const uint32_t> data);
    std::vector<uint32_t> readback(uint32_t offset, uint32_t count);
    void loadRecords(const std::filesystem::path&, uint32_t recordWords, uint32_t count);
    void gatherRecords(uint32_t offset, std::span<const uint32_t> ids);
    uint64_t generation() const;
    double dispatch(const std::filesystem::path& shader); // GPU nanoseconds
    double dispatch(const std::filesystem::path& shader, uint32_t count);
    // Explicit workgroup grid and shader-specific push constants (uint32 words).
    double dispatchGroups(const std::filesystem::path& shader, uint32_t x, uint32_t y,
                          std::initializer_list<uint32_t> constants);
    std::vector<uint32_t> readback();
private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

constexpr uint64_t elapsedTicks(uint64_t begin, uint64_t end, unsigned bits) {
    if (!bits || bits > 64) throw std::invalid_argument("timestamp bits");
    return (end - begin) & (UINT64_MAX >> (64 - bits));
}
