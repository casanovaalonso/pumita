#pragma once
#include "device.hpp"
#include "range.hpp"
#include <stdexcept>
#include <vulkan/vulkan.hpp>

namespace quant_amd {
// Offsets and capacities in uint32 words. Check every span in 64 bits before
// allowing the shader to do its own indexing in 32 bits.
inline void validateKernel(const vk::PhysicalDeviceLimits& limits, uint64_t words,
                           std::string_view name, unsigned x, unsigned y,
                           const uint32_t* p, unsigned n) {
    if (!x || !y || x > limits.maxComputeWorkGroupCount[0] || y > limits.maxComputeWorkGroupCount[1])
        throw std::runtime_error("Invalid dispatch");
    if (!p || !n || n > 32) throw std::runtime_error("Invalid constants");
    for (auto shader : shaders) {
        if (shader.name != name) continue;
        if (shader.invocations > limits.maxComputeWorkGroupInvocations ||
            shader.invocations > limits.maxComputeWorkGroupSize[0] ||
            shader.shared > limits.maxComputeSharedMemorySize)
            throw std::runtime_error("Shader exceeds device limits");
        if (n != (name == "engine_h64" ? 3u : name == "engine_ldlq" ? 7u :
                  name == "ldlq_step" ? 4u : 5u))
            throw std::runtime_error("Invalid shader constants");
        struct Span { uint64_t base, size; bool output; };
        Span spans[5];
        unsigned count = 0;
        auto add = [&](uint64_t base, uint64_t size, bool output = false) {
            if (!fits(words,base,size)) throw std::runtime_error("Shader range exceeds arena");
            for (unsigned i = 0; i < count; ++i) {
                auto other = spans[i];
                if ((output || other.output) && base < other.base + other.size && other.base < base + size)
                    throw std::runtime_error("Shader input/output overlap");
            }
            spans[count++] = {base,size,output};
        };
        auto shape = [](bool ok) {
            if (!ok) throw std::runtime_error("Invalid shader shape");
        };
        if (name == "ldlq_step") {
            const uint64_t rows = p[0], cols = p[1];
            shape(x == rows && y == 1 && cols <= 65536 && cols % 64 == 0 &&
                  p[2] < cols/64 && p[3] <= 1);
            // Contiguous arena, no user-provided offsets. Keep shader indices 32-bit.
            const auto need = 4096 + cols + cols*cols + 64*cols +
                              2*rows*cols + rows*64 + 5*rows*(cols/64);
            if (need > UINT32_MAX || need > words)
                throw std::runtime_error("LDLQ range exceeds arena");
        } else if (name == "engine_h64") {
            shape(64ull*x == p[2]);
            add(p[0],uint64_t(p[2])*y);
            add(p[1],uint64_t(p[2])*y,true);
        } else if (name == "engine_ldlq") {
            // 196608 packed words and 24576 pairs of scales per matrix.
            const uint64_t cols = p[3] ? 4096 : 768;
            const uint64_t rows = p[3] ? 768 : 4096;
            shape(p[3] <= 1 && x <= rows && p[4] >= 442368 && !(p[4]%2) && (!p[6] || y == 1));
            const uint64_t start = uint64_t(p[0]) + p[3]*(p[4]/2);
            add(start,uint64_t(y-1)*p[4]+196608+x*cols/128);
            add(p[1],cols*(p[3] ? y : 1));
            add(p[5],4096);
            add(p[2],rows*(y-1)+x,true);
            if (p[6]) add(p[6],x*cols,true);
        } else {
            const bool exact = name == "trellis_viterbi";
            const uint64_t groups = exact ? x : p[3];
            shape(y == 1 && (exact || (groups+63)/64 == x));
            add(p[0],64*groups);
            add(p[2],4096);
            if (exact) {
                add(p[3],64);
                add(p[4],groups);
            } else if (p[4]) add(p[4],64);
            add(p[1],5*groups,true);
        }
        return;
    }
}
} // namespace quant_amd

#ifdef MOE_DISPATCH_TEST
struct Session;
extern "C" {
const char* create_session(const char*, const uint64_t*, unsigned, Session**, void**, void**);
const char* dispatch_kernel(Session*, const char*, unsigned, unsigned, const uint32_t*, unsigned);
const char* transfer_buffer(Session*, unsigned, uint64_t, uint64_t, unsigned);
const char* flush_session(Session*);
const char* cancel_session(Session*);
void destroy_session(Session*);
}

enum class Fault { none, allocate, submit };
extern Fault fault;
extern unsigned submits;
void checkValidation(Session*);
#endif
