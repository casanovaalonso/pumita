#include "common.hpp"
#include <chrono>
#include <cstdio>

namespace {
using U = unsigned;
constexpr U MiB = 1u << 20;

struct Trial {
    U threads, width, unroll;
    int active_blocks, registers;
    float event_ms, wall_ms;
};
struct Device {
    char name[256];
    int index, runtime, units, warp, max_threads, l2;
};
static_assert(sizeof(Trial) == 28 && sizeof(Device) == 280);

struct Event {
    hipEvent_t value{};
    Event() { HIP_CHECK(hipEventCreate(&value)); }
    ~Event() { (void)hipEventDestroy(value); }
    Event(const Event&) = delete;
};

// A permutation of 32-bit indices. Each source word is distinct, even across
// copy slots. Complementing the expected word poisons every destination byte.
__device__ U pattern(U i) {
    i = (i ^ (i >> 16)) * 0x7feb352du;
    i = (i ^ (i >> 15)) * 0x846ca68bu;
    return i ^ (i >> 16);
}

__global__ void prepare(U* src, U* dst) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    U x = pattern(i);
    src[i] = x;
    dst[i] = ~x;
}

__global__ void verify(const U* src, const U* dst, U* invalid) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    U x = pattern(i);
    if (src[i] != x || dst[i] != x) atomicExch(invalid, 1u);
}

// Each instruction touches a contiguous stripe of lanes. Load all stripes
// before storing so the scheduler can overlap independent memory requests.
template<class T, U N>
__global__ void copy_kernel(T* __restrict__ dst, const T* __restrict__ src) {
    U base = blockIdx.x * (blockDim.x * N) + threadIdx.x;
    T values[N];
    #pragma unroll
    for (U j = 0; j < N; ++j) values[j] = src[base + j * blockDim.x];
    #pragma unroll
    for (U j = 0; j < N; ++j) dst[base + j * blockDim.x] = values[j];
}

struct Sweep {
    U bytes, copies, words;
    Buffer<U> src, dst, invalid;
    Event start, stop;

    Sweep(U size, U count)
        : bytes(size), copies(count), words(size * count / sizeof(U)),
          src(words), dst(words), invalid(1) {}

    template<class T, U N>
    void measure(Trial& t) {
        using Clock = std::chrono::steady_clock;
        if constexpr (N != 0) {
            auto kernel = copy_kernel<T, N>;
            hipFuncAttributes a{};
            HIP_CHECK(hipFuncGetAttributes(&a, reinterpret_cast<const void*>(kernel)));
            t.registers = a.numRegs;
            HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(
                &t.active_blocks, kernel, t.threads, 0));
        }
        HIP_CHECK(hipMemsetAsync(invalid.p, 0, sizeof(U), nullptr));
        prepare<<<words / 256, 256>>>(src.p, dst.p);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipStreamSynchronize(nullptr));

        auto before = Clock::now();
        HIP_CHECK(hipEventRecord(start.value));
        for (U slot = 0; slot < copies; ++slot) {
            U offset = slot * (bytes / sizeof(U));
            auto* in = reinterpret_cast<const T*>(src.p + offset);
            auto* out = reinterpret_cast<T*>(dst.p + offset);
            if constexpr (N == 0) {
                HIP_CHECK(hipMemcpyAsync(out, in, bytes, hipMemcpyDeviceToDevice, nullptr));
            } else {
                // Sizes in whole MiB divide exactly for all supported tiles.
                U grid = bytes / (sizeof(T) * N * t.threads);
                copy_kernel<T, N><<<grid, t.threads>>>(out, in);
                HIP_CHECK(hipGetLastError());
            }
        }
        HIP_CHECK(hipEventRecord(stop.value));
        HIP_CHECK(hipEventSynchronize(stop.value));
        t.wall_ms = std::chrono::duration<float, std::milli>(Clock::now() - before).count();
        HIP_CHECK(hipEventElapsedTime(&t.event_ms, start.value, stop.value));

        verify<<<words / 256, 256>>>(src.p, dst.p, invalid.p);
        HIP_CHECK(hipGetLastError());
        U bad;
        HIP_CHECK(hipMemcpy(&bad, invalid.p, sizeof(U), hipMemcpyDeviceToHost));
        if (bad) throw std::runtime_error("Copy verification failed");
    }

    void run(Trial& t) {
        if (!t.threads && !t.width && !t.unroll) return measure<U, 0>(t);
        if (t.threads == 128 || t.threads == 256 || t.threads == 512) {
            if (t.width == 4 && t.unroll == 1) return measure<U, 1>(t);
            if (t.width == 16 && t.unroll == 1) return measure<uint4, 1>(t);
            if (t.width == 16 && t.unroll == 4) return measure<uint4, 4>(t);
            if (t.width == 16 && t.unroll == 8) return measure<uint4, 8>(t);
        }
        throw std::runtime_error("Invalid copy configuration");
    }
};
}

extern "C"
#ifndef __HIP_DEVICE_COMPILE__
__declspec(dllexport)
#endif
const char* bandwidth_sweep(
        U mib, U copies, Trial* trials, U count, Device* info) {
    static thread_local char error[512];
    U i = 0;
    try {
        if (!mib || !copies || mib > 1024 / copies || !trials || !count || !info)
            throw std::runtime_error("Invalid sweep or more than 1 GiB per buffer");
        HIP_CHECK(hipGetDevice(&info->index));
        HIP_CHECK(hipRuntimeGetVersion(&info->runtime));
        hipDeviceProp_t prop{};
        HIP_CHECK(hipGetDeviceProperties(&prop, info->index));
        std::snprintf(info->name, sizeof(info->name), "%s %s", prop.name, prop.gcnArchName);
        info->units = prop.multiProcessorCount;
        info->warp = prop.warpSize;
        info->max_threads = prop.maxThreadsPerMultiProcessor;
        info->l2 = prop.l2CacheSize;
        if (prop.l2CacheSize > 0 && mib * MiB <= U(prop.l2CacheSize))
            throw std::runtime_error("Choose a copy size larger than device L2");
        Sweep sweep(mib * MiB, copies);
        for (; i < count; ++i) sweep.run(trials[i]);
        return nullptr;
    } catch (const std::exception& e) {
        std::snprintf(error, sizeof(error), "Trial %u: %s", i, e.what());
        return error;
    }
}
