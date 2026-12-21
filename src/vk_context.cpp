#include "vk_context.hpp"
#include "vk_device.hpp"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <iostream>

namespace {
using Usage = vk::BufferUsageFlagBits;
using Mem = vk::MemoryPropertyFlagBits;
using Stage = vk::PipelineStageFlagBits;
using Access = vk::AccessFlagBits;

struct Buffer {
    vk::raii::DeviceMemory memory{nullptr};
    vk::raii::Buffer handle{nullptr};
    vk::DeviceSize bytes;
    bool explicitCacheOps = true;

    Buffer(Gpu& gpu, vk::DeviceSize size, vk::BufferUsageFlags usage, Mem required)
        : handle(gpu.device.createBuffer(vk::BufferCreateInfo({}, size, usage))), bytes(size) {
        auto req = handle.getMemoryRequirements();
        auto props = gpu.physical.getMemoryProperties();
        for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
            auto flags = props.memoryTypes[i].propertyFlags;
            if (!(req.memoryTypeBits & (1u << i)) || !(flags & required)) continue;
            // In Debug exercise the explicit cache operations even on
            // coherent heaps, where Vulkan permits them as no-ops.
            if (required == Mem::eHostVisible) {
                const bool coherent = bool(flags & Mem::eHostCoherent);
                std::cout << (usage == Usage::eTransferSrc ? "upload" : "readback")
                          << "MemoryType=" << i << " coherent=" << coherent << '\n';
#ifndef MOE_VALIDATE
                explicitCacheOps = !coherent;
#endif
            }
            memory = gpu.device.allocateMemory({req.size, i});
            handle.bindMemory(*memory, 0);
            return;
        }
        throw std::runtime_error("No compatible Vulkan memory type");
    }
};

// A dedicated allocation is mapped in full. Offset zero is atom-aligned
// and VK_WHOLE_SIZE ends at the allocation boundary even for a short tail.
struct Mapping {
    Buffer& buffer;
    void* ptr;
    explicit Mapping(Buffer& b) : buffer(b), ptr(b.memory.mapMemory(0, VK_WHOLE_SIZE)) {}
    ~Mapping() { buffer.memory.unmapMemory(); }
    vk::MappedMemoryRange range() const { return {*buffer.memory, 0, VK_WHOLE_SIZE}; }
};

std::vector<uint32_t> readShader(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const std::streamoff bytes = file.tellg();
    if (bytes < 20 || bytes % 4) throw std::runtime_error("Missing or truncated SPIR-V: " + path.string());
    std::vector<uint32_t> code(static_cast<size_t>(bytes) / 4);
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(code.data()), bytes) || code.front() != 0x07230203u)
        throw std::runtime_error("Invalid SPIR-V: " + path.string());
    return code;
}
}

struct Context::Impl {
    Gpu gpu;
    vk::raii::Queue queue;
    vk::raii::CommandPool pool;
    std::unique_ptr<Buffer> storage;
    std::unique_ptr<Buffer> records;
    vk::DeviceSize stride = 0;
    uint64_t generation = 0;

    explicit Impl(const std::string& name)
        : gpu(name), queue(gpu.device.getQueue(gpu.family, 0)),
          pool(gpu.device.createCommandPool({vk::CommandPoolCreateFlagBits::eTransient, gpu.family})) {
        gpu.checkValidation();
    }

    // One queue, one completed submission at a time. Make writes from the
    // previous transfer or dispatch visible to the next Vulkan operation.
    template<class Record>
    void submit(Record record) {
        auto commands = gpu.device.allocateCommandBuffers({*pool, vk::CommandBufferLevel::ePrimary, 1});
        auto& cmd = commands.front();
        cmd.begin({vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
        const vk::MemoryBarrier barrier(Access::eTransferWrite | Access::eShaderWrite,
            Access::eTransferRead | Access::eTransferWrite | Access::eShaderRead | Access::eShaderWrite);
        cmd.pipelineBarrier(Stage::eTransfer | Stage::eComputeShader,
                            Stage::eTransfer | Stage::eComputeShader, {}, barrier, {}, {});
        record(cmd);
        cmd.end();
        auto fence = gpu.device.createFence({});
        vk::SubmitInfo info;
        info.setCommandBuffers(*cmd);
        queue.submit(info, *fence);
        if (gpu.device.waitForFences(*fence, true, UINT64_MAX) != vk::Result::eSuccess)
            throw std::runtime_error("Vulkan fence wait failed");
        gpu.checkValidation();
    }

    Buffer& current() {
        if (!storage) throw std::logic_error("Upload required");
        return *storage;
    }
};

Context::Context(const std::string& name) : impl(std::make_unique<Impl>(name)) {}
Context::~Context() = default;
std::string Context::deviceName() const {
    return impl->gpu.physical.getProperties().deviceName.data();
}
bool Context::isDiscrete() const {
    return impl->gpu.physical.getProperties().deviceType == vk::PhysicalDeviceType::eDiscreteGpu;
}

void Context::upload(std::span<const uint32_t> data) {
    auto& gpu = impl->gpu;
    const auto size = data.size_bytes();
    if (data.empty() || size > gpu.physical.getProperties().limits.maxStorageBufferRange)
        throw std::invalid_argument("Storage buffer size out of range");
    Buffer staging(gpu, size, Usage::eTransferSrc, Mem::eHostVisible);
    {
        Mapping map(staging);
        std::memcpy(map.ptr, data.data(), size);
        if (staging.explicitCacheOps) gpu.device.flushMappedMemoryRanges(map.range());
    }
    auto next = std::make_unique<Buffer>(gpu, size,
        Usage::eStorageBuffer | Usage::eTransferSrc | Usage::eTransferDst, Mem::eDeviceLocal);
    impl->submit([&](auto& cmd) {
        cmd.copyBuffer(*staging.handle, *next->handle, vk::BufferCopy(0, 0, size));
    });
    impl->storage = std::move(next);
    ++impl->generation;
}

uint64_t Context::generation() const { return impl->generation; }

void Context::update(uint32_t offset, std::span<const uint32_t> data) {
    auto& dst = impl->current();
    const vk::DeviceSize start = 4ull * offset;
    if (data.empty() || start >= dst.bytes || data.size_bytes() > dst.bytes - start)
        throw std::out_of_range("Update exceeds storage");
    Buffer staging(impl->gpu, data.size_bytes(), Usage::eTransferSrc, Mem::eHostVisible);
    {
        Mapping map(staging);
        std::memcpy(map.ptr, data.data(), data.size_bytes());
        if (staging.explicitCacheOps) impl->gpu.device.flushMappedMemoryRanges(map.range());
    }
    impl->submit([&](auto& cmd) {
        cmd.copyBuffer(*staging.handle, *dst.handle, vk::BufferCopy(0, start, staging.bytes));
    });
}

void Context::loadRecords(const std::filesystem::path& path, uint32_t recordWords, uint32_t count) {
    const vk::DeviceSize stride = 4ull * recordWords;
    if (!stride || !count || UINT64_MAX / stride < count || std::filesystem::file_size(path) != stride * count)
        throw std::invalid_argument("Invalid bank length: " + path.string());
    std::ifstream in(path, std::ios::binary);
    auto bank = std::make_unique<Buffer>(impl->gpu, stride * count,
        Usage::eTransferDst | Usage::eTransferSrc, Mem::eDeviceLocal);
    Buffer staging(impl->gpu, std::min<vk::DeviceSize>(bank->bytes, 16ull << 20),
                   Usage::eTransferSrc, Mem::eHostVisible);
    Mapping map(staging);
    for (vk::DeviceSize at = 0; at < bank->bytes; at += staging.bytes) {
        const auto size = std::min(staging.bytes, bank->bytes - at);
        if (!in.read(static_cast<char*>(map.ptr), size)) throw std::runtime_error("Short bank read");
        if (staging.explicitCacheOps) impl->gpu.device.flushMappedMemoryRanges(map.range());
        impl->submit([&](auto& cmd) {
            cmd.copyBuffer(*staging.handle, *bank->handle, vk::BufferCopy(0, at, size));
        });
    }
    impl->records = std::move(bank);
    impl->stride = stride;
    ++impl->generation;
}

void Context::gatherRecords(uint32_t offset, std::span<const uint32_t> ids) {
    auto& dst = impl->current();
    const vk::DeviceSize start = 4ull * offset;
    if (!impl->records || ids.empty() || start >= dst.bytes || ids.size() > (dst.bytes-start)/impl->stride)
        throw std::out_of_range("Invalid record destination");
    std::vector<vk::BufferCopy> copies;
    for (auto id : ids) {
        if (id >= impl->records->bytes / impl->stride) throw std::out_of_range("Invalid record ID");
        copies.emplace_back(id * impl->stride, start + copies.size()*impl->stride, impl->stride);
    }
    impl->submit([&](auto& cmd) {
        cmd.copyBuffer(*impl->records->handle, *dst.handle, copies);
    });
}

std::vector<uint32_t> Context::readback() {
    return readback(0, static_cast<uint32_t>(impl->current().bytes / 4));
}

std::vector<uint32_t> Context::readback(uint32_t offset, uint32_t count) {
    auto& src = impl->current();
    const vk::DeviceSize start = 4ull * offset, size = 4ull * count;
    if (!count || start + size > src.bytes) throw std::out_of_range("Read exceeds storage");
    auto& gpu = impl->gpu;
    Buffer staging(gpu, size, Usage::eTransferDst, Mem::eHostVisible);
    impl->submit([&](auto& cmd) {
        cmd.copyBuffer(*src.handle, *staging.handle, vk::BufferCopy(start, 0, size));
        cmd.pipelineBarrier(Stage::eTransfer, Stage::eHost, {},
            vk::MemoryBarrier(Access::eTransferWrite, Access::eHostRead), {}, {});
    });
    std::vector<uint32_t> result(count);
    Mapping map(staging);
    if (staging.explicitCacheOps) gpu.device.invalidateMappedMemoryRanges(map.range());
    std::memcpy(result.data(), map.ptr, size);
    gpu.checkValidation();
    return result;
}

double Context::dispatch(const std::filesystem::path& shader) {
    return dispatch(shader, static_cast<uint32_t>(impl->current().bytes / 4));
}

double Context::dispatch(const std::filesystem::path& shader, uint32_t count) {
    if (count == 0 || count > impl->current().bytes / 4)
        throw std::invalid_argument("Invocation count out of range");
    return dispatchGroups(shader, (count + 63) / 64, 1, {count});
}

double Context::dispatchGroups(const std::filesystem::path& shader, uint32_t x, uint32_t y,
                               std::initializer_list<uint32_t> constants) {
    auto& buffer = impl->current();
    auto& gpu = impl->gpu;
    auto& dev = gpu.device;
    const auto limits = gpu.physical.getProperties().limits;
    if (!x || !y || x > limits.maxComputeWorkGroupCount[0] || y > limits.maxComputeWorkGroupCount[1])
        throw std::invalid_argument("Invalid workgroup grid");
    if (!constants.size() || constants.size() > limits.maxPushConstantsSize / 4)
        throw std::invalid_argument("Invalid push constants");
    const auto size = static_cast<uint32_t>(constants.size());
    const auto code = readShader(shader);
    auto module = dev.createShaderModule(vk::ShaderModuleCreateInfo{}.setCode(code));
    constexpr auto compute = vk::ShaderStageFlagBits::eCompute;
    constexpr auto storage = vk::DescriptorType::eStorageBuffer;
    const vk::DescriptorSetLayoutBinding binding(0, storage, 1, compute);
    auto setLayout = dev.createDescriptorSetLayout(vk::DescriptorSetLayoutCreateInfo{}.setBindings(binding));
    const vk::PushConstantRange range(compute, 0, 4 * size);
    auto layout = dev.createPipelineLayout(vk::PipelineLayoutCreateInfo{}
        .setSetLayouts(*setLayout).setPushConstantRanges(range));
    const vk::PipelineShaderStageCreateInfo stage({}, compute, *module, "main");
    auto pipeline = dev.createComputePipeline(nullptr, vk::ComputePipelineCreateInfo({}, stage, *layout));
    const vk::DescriptorPoolSize slots(storage, 1);
    auto pool = dev.createDescriptorPool(vk::DescriptorPoolCreateInfo(
        vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet, 1).setPoolSizes(slots));
    auto sets = dev.allocateDescriptorSets(vk::DescriptorSetAllocateInfo(*pool).setSetLayouts(*setLayout));
    auto set = *sets.front();
    const vk::DescriptorBufferInfo info(*buffer.handle, 0, buffer.bytes);
    dev.updateDescriptorSets(vk::WriteDescriptorSet(set, 0, 0, 1, storage).setBufferInfo(info), {});
    auto queries = dev.createQueryPool({{}, vk::QueryType::eTimestamp, 2});
    impl->submit([&](vk::raii::CommandBuffer& cmd) {
        cmd.resetQueryPool(*queries, 0, 2);
        cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *pipeline);
        cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *layout, 0, set, {});
        cmd.pushConstants<uint32_t>(*layout, compute, 0, {size, constants.begin()});
        cmd.writeTimestamp(Stage::eTopOfPipe, *queries, 0);
        cmd.dispatch(x, y, 1);
        cmd.writeTimestamp(Stage::eBottomOfPipe, *queries, 1);
    });
    const auto ticks = queries.getResults<uint64_t>(0, 2, 16, 8,
        vk::QueryResultFlagBits::e64 | vk::QueryResultFlagBits::eWait);
    gpu.checkValidation();
    if (ticks.result != vk::Result::eSuccess) throw std::runtime_error("Timestamp unavailable");
    return double(elapsedTicks(ticks.value[0], ticks.value[1], gpu.timestampBits)) * limits.timestampPeriod;
}
