#include "bench_vk.hpp"
#include "quant/dispatch.hpp"
#include <cstring>
#include <cstdio>
#ifdef QUANT_EMBED_ENCODER
#include <quant_encoder_assets.hpp>
#endif

// The Python planner submits one chain at a time. A host read retires the
// chain, so the mapped transfer buffers never race the next expert gather.
#ifdef MOE_DISPATCH_TEST
Fault fault{};
unsigned submits{};
#endif
using namespace moe::bench;
constexpr Size stagingSize = 64ull << 20;
constexpr auto arenaUsage = Usage::eStorageBuffer|Usage::eTransferSrc|Usage::eTransferDst;

// Mirror Allocation's first-compatible-type policy including its split between
// coherent system staging and local VRAM. Account for driver padding per heap.
static vk::PhysicalDeviceLimits preflight(Gpu& gpu, const uint64_t* sizes, unsigned count) {
    auto props = gpu.physical.getProperties2<vk::PhysicalDeviceProperties2,
        vk::PhysicalDeviceMaintenance3Properties,vk::PhysicalDeviceMaintenance4Properties>();
    auto limits = props.get<vk::PhysicalDeviceProperties2>().properties.limits;
    if (limits.maxPerStageDescriptorStorageBuffers < 9 || limits.maxDescriptorSetStorageBuffers < 9 ||
        limits.maxPerStageResources < 9 || limits.maxPushConstantsSize < 128 ||
        limits.maxMemoryAllocationCount < count+2)
        throw std::runtime_error("Insufficient session limits");
    auto memory = gpu.physical.getMemoryProperties();
    Size needed[VK_MAX_MEMORY_HEAPS]{};
    auto reserve = [&](Size size, vk::BufferUsageFlags usage, bool host) {
        if (!size || size%4 || (!host && size > limits.maxStorageBufferRange) ||
            size > props.get<vk::PhysicalDeviceMaintenance4Properties>().maxBufferSize)
            throw std::runtime_error("Buffer outside Vulkan device limits");
        auto req = gpu.device.createBuffer({{},size,usage}).getMemoryRequirements();
        if (req.size > props.get<vk::PhysicalDeviceMaintenance3Properties>().maxMemoryAllocationSize)
            throw std::runtime_error("Buffer exceeds maximum allocation size");
        for (unsigned i=0; i<memory.memoryTypeCount; ++i) {
            auto flags = memory.memoryTypes[i].propertyFlags;
            auto heap = memory.memoryTypes[i].heapIndex;
            if (!(req.memoryTypeBits & (1u<<i))) continue;
            if (host) {
                if (!(flags & Mem::eHostVisible) || !(flags & Mem::eHostCoherent) || (flags & Mem::eDeviceLocal)) continue;
            } else if (!(flags & Mem::eDeviceLocal)) continue;
            auto available = gpu.availableBytes(heap).value_or(memory.memoryHeaps[heap].size);
            if (!quant_amd::fits(available,needed[heap],req.size))
                throw std::runtime_error("Insufficient Vulkan heap budget");
            needed[heap] += req.size;
            return;
        }
        throw std::runtime_error("No compatible Vulkan memory type");
    };
    reserve(stagingSize,Usage::eTransferSrc,true);
    reserve(stagingSize,Usage::eTransferDst,true);
    for (unsigned i=0; i<count; ++i) reserve(sizes[i],arenaUsage,false);
    return limits;
}

struct Session {
    Gpu gpu;
    vk::raii::Device& dev = gpu.device;
    vk::PhysicalDeviceLimits limits;
    Queue q{gpu,false};
    Allocation upload{gpu,stagingSize,Usage::eTransferSrc,true};
    Allocation download{gpu,stagingSize,Usage::eTransferDst,true};
    std::vector<std::unique_ptr<Allocation>> buffers;
    std::array<Size,9> sizes{};
    vk::raii::DescriptorSetLayout schema{nullptr};
    vk::raii::PipelineLayout layout{nullptr};
    vk::raii::DescriptorPool pool{nullptr};
    std::vector<vk::raii::DescriptorSet> sets;
    std::map<std::string,vk::raii::Pipeline> pipelines;
    bool open = false, closed = false, uploadPending = false;

    Session(const char* name, const uint64_t* lengths, unsigned count)
        : gpu(name,true,false,true), limits(preflight(gpu,lengths,count)) {
        vk::DescriptorBufferInfo info[9];
        for (unsigned i=0;i<9;++i) {
            if (i<count) {
                sizes[i]=lengths[i];
#ifdef MOE_DISPATCH_TEST
                if (fault == Fault::allocate) throw vk::OutOfDeviceMemoryError("injected allocation");
#endif
                buffers.emplace_back(std::make_unique<Allocation>(gpu,sizes[i],arenaUsage));
                info[i]=vk::DescriptorBufferInfo(*buffers.back()->buffer,0,sizes[i]);
            } else info[i]=info[0];
        }
        vk::DescriptorSetLayoutBinding bindings[]{{0,storage,1,compute},{1,storage,8,compute}};
        schema=dev.createDescriptorSetLayout(vk::DescriptorSetLayoutCreateInfo{}.setBindings(bindings));
        vk::PushConstantRange range(compute,0,128);
        layout=dev.createPipelineLayout(vk::PipelineLayoutCreateInfo{}.setSetLayouts(*schema).setPushConstantRanges(range));
        vk::DescriptorPoolSize slots(storage,9);
        pool=dev.createDescriptorPool(vk::DescriptorPoolCreateInfo(
            vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet,1).setPoolSizes(slots));
        sets=dev.allocateDescriptorSets(vk::DescriptorSetAllocateInfo(*pool).setSetLayouts(*schema));
        vk::WriteDescriptorSet writes[]{{*sets[0],0,0,1,storage,nullptr,info},
                                        {*sets[0],1,0,8,storage,nullptr,info+1}};
        dev.updateDescriptorSets(writes,{});
        auto& c=commands();
        c.fillBuffer(*buffers[0]->buffer,0,sizes[0],0);
        sync(c);
        finish();
    }
    ~Session() { vkDeviceWaitIdle(*dev); }
    Cmd& commands() {
        if (!open) {
            auto& cmd=q.begin(0);
            cmd.bindDescriptorSets(bind,*layout,0,*sets[0],{});
            open=true;
        }
        return q.cmds[0];
    }
    void sync(Cmd& cmd) {
        barrier(cmd,Stage::eAllCommands,Stage::eAllCommands,Access::eMemoryWrite,
                Access::eMemoryRead|Access::eMemoryWrite);
    }
    void finish() {
        if (open) {
            q.cmds[0].end();
#ifdef MOE_DISPATCH_TEST
            ++submits;
            if (fault == Fault::submit) throw vk::DeviceLostError("injected loss");
#endif
            q.submit(0);
            q.handle.waitIdle();
            open=false;
            uploadPending=false;
            gpu.checkValidation();
        }
    }
    void copy(unsigned block,Size offset,Size bytes,bool read) {
        // Uploads all read from staging offset zero at submit time.
        if (!read && uploadPending) throw std::runtime_error("Previous upload pending");
        if (block>=buffers.size() || !bytes || bytes>stagingSize || bytes%4 || offset%4 ||
            !quant_amd::fits(sizes[block],offset,bytes)) throw std::runtime_error("Invalid transfer range");
        auto& cmd=commands();
        if (read) {
            cmd.copyBuffer(*buffers[block]->buffer,*download.buffer,vk::BufferCopy(offset,0,bytes));
            barrier(cmd,Stage::eTransfer,Stage::eHost,Access::eTransferWrite,Access::eHostRead);
        } else {
            cmd.copyBuffer(*upload.buffer,*buffers[block]->buffer,vk::BufferCopy(0,offset,bytes));
            uploadPending=true;
        }
        sync(cmd);
        if (read || block) finish();
    }
    void dispatch(const char* name,unsigned x,unsigned y,const uint32_t* pc,unsigned n) {
        // Reject Windows case aliases and noncanonical paths before selecting the contract.
        if (!name || !*name || *name == '/' ||
            name[std::strspn(name,"abcdefghijklmnopqrstuvwxyz0123456789_-/")])
            throw std::runtime_error("Invalid shader name");
        quant_amd::validateKernel(limits,sizes[0]/4,name,x,y,pc,n);
        if (!pipelines.contains(name)) {
            Arena code;
#ifdef QUANT_EMBED_ENCODER
            using namespace quant_amd::assets;
            if (std::strcmp(name, "engine_h64") == 0)
                code.words.assign(std::begin(engine_h64), std::end(engine_h64));
            else if (std::strcmp(name, "trellis_encode") == 0)
                code.words.assign(std::begin(trellis_encode), std::end(trellis_encode));
            else throw std::invalid_argument("unavailable encoder kernel");
#else
            auto path=std::filesystem::path(MOE_SHADER).parent_path()/(std::string(name)+".spv");
            code.load(path,static_cast<uint32_t>(std::filesystem::file_size(path)/4));
#endif
            auto module=dev.createShaderModule(vk::ShaderModuleCreateInfo{}.setCode(code.words));
            vk::PipelineShaderStageCreateInfo stage({},compute,*module,"main");
            pipelines.emplace(name,dev.createComputePipeline(nullptr,vk::ComputePipelineCreateInfo({},stage,*layout)));
        }
        auto& cmd=commands();
        cmd.bindPipeline(bind,*pipelines.at(name));
        cmd.pushConstants<uint32_t>(*layout,compute,0,vk::ArrayProxy<const uint32_t>(n,pc));
        cmd.dispatch(x,y,1);
        sync(cmd);
    }
};
#ifdef MOE_DISPATCH_TEST
void checkValidation(Session* s) { s->gpu.checkValidation(); }
#endif
static thread_local char error[1024];
template<class F> const char* protect(F f) {
    try { f(); return nullptr; }
    catch (const std::exception& e) { std::snprintf(error,sizeof error,"%s",e.what()); return error; }
}
template<class F> const char* operate(Session* s,F f) {
    if (!s || s->closed) return "Session closed";
    auto failure = protect(f);
    if (failure) s->closed = true; // never resubmit a partially recorded or lost chain
    return failure;
}
#if defined(_WIN32) && !defined(MOE_DISPATCH_TEST)
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
API const char* create_session(const char* gpu,const uint64_t* sizes,unsigned count,Session** result,void** up,void** down) {
    return protect([&]{
        if (result) *result=nullptr;
        if (up) *up=nullptr;
        if (down) *down=nullptr;
        if (!gpu || !sizes || !count || count>9 || !result || !up || !down)
            throw std::runtime_error("Invalid session arguments");
        auto s=std::make_unique<Session>(gpu,sizes,count);
        *up=s->upload.ptr;
        *down=s->download.ptr;
        *result=s.release();
    });
}
API const char* dispatch_kernel(Session* s,const char* name,unsigned x,unsigned y,const uint32_t* pc,unsigned n) {
    return operate(s,[&]{s->dispatch(name,x,y,pc,n);});
}
API const char* transfer_buffer(Session* s,unsigned block,uint64_t offset,uint64_t bytes,unsigned read) {
    return operate(s,[&]{s->copy(block,offset,bytes,read!=0);});
}
API const char* flush_session(Session* s) { return operate(s,[&]{s->finish();}); }
// Single-threaded cancellation at command boundaries. Pending work is discarded
// on destruction. Already submitted work is synchronous and cannot be recalled.
API const char* cancel_session(Session* s) { return operate(s,[&]{s->closed=true;}); }
API void destroy_session(Session* s) { delete s; }
