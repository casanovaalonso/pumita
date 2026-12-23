#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include "quant/dispatch.hpp"
#include <memory>
#include <cstring>

static void check(const char* message, std::string_view expected = {}) {
    if (expected.empty() ? message != nullptr :
        !message || std::string_view(message).find(expected) == std::string_view::npos)
        throw std::runtime_error(message ? message : "missing failure");
}

static void boundaries() {
    vk::PhysicalDeviceLimits limits{};
    limits.maxComputeWorkGroupCount[0] = 65535;
    limits.maxComputeWorkGroupCount[1] = 65535;
    limits.maxComputeWorkGroupSize[0] = limits.maxComputeWorkGroupInvocations = 256;
    limits.maxComputeSharedMemorySize = 25600;
    auto test = [&](const char* shader, uint32_t x, uint32_t y, uint64_t words,
                    std::initializer_list<uint32_t> pc, std::string_view expected = {}) {
        try {
            quant_amd::validateKernel(limits, words, shader, x, y, pc.begin(), static_cast<unsigned>(pc.size()));
        } catch (const std::runtime_error& e) {
            check(e.what(),expected);
            return;
        }
        check(nullptr,expected);
    };
    test("engine_h64", 1, 1, 128, {0,64,64});
    test("engine_h64", 1, 1, 128, {0,63,64}, "overlap");
    test("engine_h64", 1, 1, 128, {0,64,65}, "shape");
    test("engine_h64", 2, 1, 128, {0,64,128}, "range");
    test("engine_ldlq", 4096, 1, 230144, {0,221184,221952,0,442368,226048,0});
    test("engine_ldlq", 4097, 1, 230144, {0,221184,221952,0,442368,226048,0}, "shape");
    test("trellis_encode", 1, 1, 4165, {4096,4160,0,1,0});
    // One row, one block. Table, diagonal, L, inverse, weights,
    // errors, target, five-word beam record.
    test("ldlq_step", 1, 1, 12549, {1,64,0,0});
    test("ldlq_step", 1, 1, 12548, {1,64,0,1}, "range");
    test("ldlq_step", 1, 1, 12549, {1,64,1,0}, "shape");
    test("ldlq_step", 1, 1, 12549, {1,64,0,2}, "shape");
    test("ldlq_step", 1, 1, 12549, {1,63,0,1}, "shape");
    test("ldlq_step", 1, 1, 12549, {2,64,0,1}, "shape");
    test("ldlq_step", 1, 1, 12549, {1,0xffffffc0u,0,0}, "shape");
    test("trellis_encode", 1, 1, 4165, {4096,4160,0,65,0}, "shape");
    test("trellis_encode", 1, 1, 4165, {4096,4160,0,1,4165}, "range");
    test("trellis_viterbi", 1, 1, 4230, {4160,4225,0,4096,4224});
    test("trellis_viterbi", 1, 1, 4229, {4160,4225,0,4096,4224}, "range");
    test("trellis_viterbi", 1, 1, 4230, {4160,4225,0,4096,~0u}, "range");
    test("trellis_viterbi", 1, 2, 4230, {4160,4225,0,4096,4224}, "shape");
    test("trellis_viterbi", 1, 1, 4230, {4160,4225,0,4096}, "constants");
    limits.maxComputeSharedMemorySize--;
    test("trellis_viterbi", 1, 1, 4230, {4160,4225,0,4096,4224}, "limits");
    limits.maxComputeSharedMemorySize++;
    limits.maxComputeWorkGroupSize[0]--;
    test("trellis_viterbi", 1, 1, 4230, {4160,4225,0,4096,4224}, "limits");
    limits.maxComputeWorkGroupCount[0] = 0;
    test("engine_h64", 1, 1, 128, {0,64,64}, "dispatch");
}

int main(int argc, char** argv) try {
    boundaries();
    auto selector = argc > 1 ? argv[1] : "auto";
    uint64_t size = 512;
    Session* raw = reinterpret_cast<Session*>(&size);
    void *up = &size, *down = &size;
    check(create_session(selector,&size,0,&raw,&up,&down), "Invalid session arguments");
    if (raw || up || down || submits) throw std::runtime_error("stale session outputs");
    fault = Fault::allocate;
    check(create_session(selector,&size,1,&raw,&up,&down), "injected allocation");
    if (raw || up || down || submits) throw std::runtime_error("partial allocation exposed");
    fault = Fault::none;
    {
        check(create_session(selector,&size,1,&raw,&up,&down));
        std::unique_ptr<Session,decltype(&destroy_session)> session(raw,destroy_session);
        std::memset(up,0,256);
        check(transfer_buffer(raw,0,0,256,0));
        check(flush_session(raw));
        check(transfer_buffer(raw,0,0,256,0));
        check(transfer_buffer(raw,0,0,256,1));
        auto before = submits;
        check(transfer_buffer(raw,0,0,256,0));
        std::memset(up,1,256);
        check(transfer_buffer(raw,0,256,256,0), "upload pending");
        check(flush_session(raw), "closed");
        if (submits != before) throw std::runtime_error("duplicate staging upload submitted");
        checkValidation(raw);
    }
    for (auto mode : {Fault::none, Fault::submit}) {
        check(create_session(selector,&size,1,&raw,&up,&down));
        std::unique_ptr<Session,decltype(&destroy_session)> session(raw,destroy_session);
        float input[64]{8.f};
        std::memcpy(up,input,sizeof input);
        auto start = std::chrono::steady_clock::now();
        check(transfer_buffer(raw,0,0,sizeof input,0));
        uint32_t params[]{0,64,64};
        check(dispatch_kernel(raw,"engine_h64",1,1,params,3));
        if (mode == Fault::none) {
            check(transfer_buffer(raw,0,256,256,1));
            float output[64];
            std::memcpy(output,down,sizeof output);
            for (float v : output) if (v != 1.f) throw std::runtime_error("H64 mismatch");
            std::cout << "hardware H64 (1,1,1) upload+pipeline+read ms="
                      << std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count() << '\n';
            check(dispatch_kernel(raw,"engine_h64",1,1,params,3));
            check(cancel_session(raw));
        } else {
            fault = mode;
            check(flush_session(raw), "injected loss");
            fault = Fault::none;
        }
        auto before = submits;
        check(flush_session(raw), "closed");
        check(transfer_buffer(raw,0,0,256,1), "closed");
        check(dispatch_kernel(raw,"engine_h64",1,1,params,3), "closed");
        if (submits != before) throw std::runtime_error("resubmission");
        checkValidation(raw);
    }
    std::cout << "simulated allocation, cancellation and device loss checks passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
