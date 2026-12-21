#pragma once
#include "vk_device.hpp"
#include "block_layout.hpp"
#include <map>
#include <optional>

namespace moe::bench {
using namespace detail;
using Usage = vk::BufferUsageFlagBits;
using Mem = vk::MemoryPropertyFlagBits;
using Stage = vk::PipelineStageFlagBits;
using Access = vk::AccessFlagBits;
using Cmd = vk::raii::CommandBuffer;
using Size = vk::DeviceSize;
constexpr auto storage = vk::DescriptorType::eStorageBuffer;
constexpr auto compute = vk::ShaderStageFlagBits::eCompute;
constexpr auto bind = vk::PipelineBindPoint::eCompute;

struct Allocation {
    vk::raii::DeviceMemory memory{nullptr};
    vk::raii::Buffer buffer{nullptr};
    Size bytes;
    uint32_t memoryType = 0;
    std::byte* ptr = nullptr;
    Allocation(Gpu& g, Size size, vk::BufferUsageFlags usage, bool host = false, bool concurrent = false) {
        uint32_t families[]{g.family, g.transferFamily};
        vk::BufferCreateInfo info({}, size, usage);
        if (concurrent && g.family != g.transferFamily)
            info.setSharingMode(vk::SharingMode::eConcurrent).setQueueFamilyIndices(families);
        buffer = g.device.createBuffer(info);
        auto req = buffer.getMemoryRequirements();
        bytes = req.size;
        auto props = g.physical.getMemoryProperties();
        for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
            auto flags = props.memoryTypes[i].propertyFlags;
            if (!(req.memoryTypeBits & (1u << i))) continue;
            if (host) {
                if (!(flags & Mem::eHostVisible) || !(flags & Mem::eHostCoherent) || (flags & Mem::eDeviceLocal)) continue;
            } else if (!(flags & Mem::eDeviceLocal)) continue;
            memoryType = i;
            memory = g.device.allocateMemory({bytes, i});
            buffer.bindMemory(*memory, 0);
            if (host) ptr = static_cast<std::byte*>(memory.mapMemory(0, VK_WHOLE_SIZE));
            return;
        }
        throw std::runtime_error(host ? "Need coherent staging in system RAM" : "Need local VRAM");
    }
    ~Allocation() { if (ptr) memory.unmapMemory(); }
};

inline void barrier(Cmd& cmd, Stage src, Stage dst, vk::AccessFlags writes, vk::AccessFlags reads) {
    cmd.pipelineBarrier(src, dst, {}, vk::MemoryBarrier(writes, reads), {}, {});
}

struct Queue {
    vk::raii::Queue handle;
    vk::raii::CommandPool pool;
    vk::raii::CommandBuffers cmds;
    vk::raii::QueryPool times;
    uint32_t bits;
    Queue(Gpu& g, bool transfer)
        : handle(g.device.getQueue(transfer ? g.transferFamily : g.family, 0)),
          pool(g.device.createCommandPool({vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
                                         transfer ? g.transferFamily : g.family})),
          cmds(g.device, {*pool, vk::CommandBufferLevel::ePrimary, 4}),
          times(g.device, {{}, vk::QueryType::eTimestamp, 16}),
          bits(transfer ? g.transferBits : g.timestampBits) {}

    Cmd& begin(uint32_t index) {
        auto& cmd = cmds[index];
        cmd.begin({});
        return cmd;
    }
    void submit(uint32_t index, uint64_t value = 0, vk::Semaphore signal = {},
                vk::Semaphore wait = {}, uint64_t waitValue = 0) {
        vk::TimelineSemaphoreSubmitInfo timeline;
        vk::SubmitInfo info;
        vk::PipelineStageFlags stage = Stage::eAllCommands;
        info.setCommandBuffers(*cmds[index]);
        if (wait) {
            timeline.setWaitSemaphoreValues(waitValue ? waitValue : value);
            info.setWaitSemaphores(wait).setWaitDstStageMask(stage);
        }
        if (signal) {
            timeline.setSignalSemaphoreValues(value);
            info.setSignalSemaphores(signal);
        }
        info.pNext = &timeline;
        handle.submit(info);
    }
    double milliseconds(uint32_t first, uint32_t last, double period) const {
        return elapsedTicks(t[first], t[last], bits) * period / 1e6;
    }
    uint64_t t[16]{};
    void read(Gpu& g, uint32_t count) {
        auto result = vkGetQueryPoolResults(*g.device, *times, 0, count, sizeof t, t, 8,
                                            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        if (result != VK_SUCCESS) throw std::runtime_error("Timestamp read failed");
    }
};

struct Engine : BlockLayout {
    Gpu& gpu;
    vk::raii::Device& dev;
    bool resident, dual;
    LayerSpec layer;
    Size record = layer.bytes, recordWords = record / 4;
    uint32_t scratch = arena.reserveWords(16384);
    Size arenaBytes = arena.words.size()*4;
    Size window = record * (resident ? 64 : experts);
    Allocation work{gpu, arenaBytes, Usage::eStorageBuffer | Usage::eTransferDst | Usage::eTransferSrc};
    Allocation bank{gpu, resident ? candidates*record : window, Usage::eStorageBuffer | Usage::eTransferDst, false, dual};
    Allocation host{gpu, arenaBytes, Usage::eTransferSrc | Usage::eTransferDst, true};
    std::optional<Allocation> ring;
    Queue q{gpu, false}, dma{gpu, dual};
    vk::raii::Semaphore timeline() {
        vk::SemaphoreTypeCreateInfo type(vk::SemaphoreType::eTimeline);
        return dev.createSemaphore(vk::SemaphoreCreateInfo{}.setPNext(&type));
    }
    vk::raii::Semaphore ready = timeline(), copied = timeline(), done = timeline();
    vk::raii::DescriptorSetLayout schema{nullptr};
    vk::raii::PipelineLayout layout{nullptr};
    vk::raii::DescriptorPool pool{nullptr};
    std::vector<vk::raii::DescriptorSet> sets;
    std::map<std::string,vk::raii::Pipeline> pipelines;
    double period = gpu.physical.getProperties().limits.timestampPeriod;

    Engine(Gpu& g, const Path& refs, const Path& data, bool full, bool two, const Words& ram, LayerSpec spec,
           const Allocation* source = nullptr)
        : BlockLayout(refs/"rotations", data, false, spec), gpu(g), dev(g.device), resident(full), dual(two), layer(spec) {
        auto limits = gpu.physical.getProperties().limits;
        if (limits.maxPerStageDescriptorStorageBuffers < 9 || limits.maxDescriptorSetStorageBuffers < 9 ||
            std::max(window, arenaBytes) > limits.maxStorageBufferRange ||
            window % limits.minStorageBufferOffsetAlignment || (dual && g.family == g.transferFamily))
            throw std::runtime_error("Unsupported device limits or no dedicated transfer queue");
        vk::DescriptorSetLayoutBinding bindings[]{{0, storage, 1, compute}, {1, storage, 8, compute}};
        schema = dev.createDescriptorSetLayout(vk::DescriptorSetLayoutCreateInfo{}.setBindings(bindings));
        vk::PushConstantRange range(compute, 0, 64);
        layout = dev.createPipelineLayout(vk::PipelineLayoutCreateInfo{}.setSetLayouts(*schema).setPushConstantRanges(range));
        vk::DescriptorPoolSize slots(storage, 9);
        pool = dev.createDescriptorPool(vk::DescriptorPoolCreateInfo(
            vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet, 1).setPoolSizes(slots));
        sets = dev.allocateDescriptorSets(vk::DescriptorSetAllocateInfo(*pool).setSetLayouts(*schema));
        vk::DescriptorBufferInfo base(*work.buffer, 0, arenaBytes), parts[8];
        for (unsigned i=0; i<8; ++i) parts[i] = vk::DescriptorBufferInfo(*bank.buffer, full ? i*window : 0, window);
        vk::WriteDescriptorSet writes[]{
            vk::WriteDescriptorSet(*sets[0],0,0,1,storage).setBufferInfo(base),
            vk::WriteDescriptorSet(*sets[0],1,0,8,storage).setBufferInfo(parts)};
        dev.updateDescriptorSets(writes, {});
        memcpy(host.ptr, arena.words.data(), arenaBytes);
        transfer(true, arenaBytes);
        if (full && source) {
            auto& cmd = q.begin(3);
            cmd.copyBuffer(*source->buffer,*bank.buffer,vk::BufferCopy(0,0,candidates*record));
            cmd.end();
            q.submit(3);
            q.handle.waitIdle();
        } else if (full) {
            ring.emplace(gpu, record*experts*3, Usage::eTransferSrc, true, dual);
            for (Size i=0; i<candidates; i+=experts) {
                Size bytes = std::min<Size>(experts, candidates-i)*record;
                memcpy(ring->ptr, ram.data()+i*recordWords, bytes);
                auto& cmd = q.begin(3);
                cmd.copyBuffer(*ring->buffer, *bank.buffer, vk::BufferCopy(0,i*record,bytes));
                cmd.end();
                q.submit(3);
                q.handle.waitIdle();
            }
        }
    }
    ~Engine() { vkDeviceWaitIdle(*dev); }
    void transfer(bool upload, Size bytes) {
        auto& cmd = q.begin(3);
        if (upload) cmd.copyBuffer(*host.buffer, *work.buffer, vk::BufferCopy(0,0,bytes));
        else {
            barrier(cmd, Stage::eComputeShader, Stage::eTransfer, Access::eShaderWrite, Access::eTransferRead);
            cmd.copyBuffer(*work.buffer, *host.buffer, vk::BufferCopy(0,0,bytes));
            barrier(cmd, Stage::eTransfer, Stage::eHost, Access::eTransferWrite, Access::eHostRead);
        }
        cmd.end();
        q.submit(3);
        q.handle.waitIdle();
    }
    void wait(vk::Semaphore semaphore, uint64_t value) {
        if (dev.waitSemaphores(vk::SemaphoreWaitInfo{}.setSemaphores(semaphore).setValues(value), UINT64_MAX)
            != vk::Result::eSuccess) throw std::runtime_error("Timeline wait failed");
    }
    void dispatch(Cmd& cmd, const std::string& name, uint32_t x, uint32_t y, const Words& pc) {
        if (!pipelines.contains(name)) {
            auto path = Path(MOE_SHADER).parent_path() / (name+".spv");
            Arena code;
            code.load(path, static_cast<uint32_t>(std::filesystem::file_size(path)/4));
            auto module = dev.createShaderModule(vk::ShaderModuleCreateInfo{}.setCode(code.words));
            vk::PipelineShaderStageCreateInfo stage({}, compute, *module, "main");
            pipelines.emplace(name, dev.createComputePipeline(nullptr, vk::ComputePipelineCreateInfo({},stage,*layout)));
        }
        cmd.bindPipeline(bind, *pipelines.at(name));
        cmd.bindDescriptorSets(bind, *layout, 0, *sets[0], {});
        cmd.pushConstants<uint32_t>(*layout, compute, 0, pc);
        cmd.dispatch(x,y,1);
        barrier(cmd, Stage::eComputeShader, Stage::eComputeShader, Access::eShaderWrite, Access::eShaderRead|Access::eShaderWrite);
    }
};
}

