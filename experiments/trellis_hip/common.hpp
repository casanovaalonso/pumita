#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#ifndef TRELLIS_TILED
#include <hipsolver/hipsolver.h>
#endif
#include <stdexcept>
#include <string>

inline void check_hip(hipError_t code, const char* operation) {
    if (code != hipSuccess)
        throw std::runtime_error(std::string(operation) + ": " + hipGetErrorString(code));
}
#define HIP_CHECK(expr) check_hip((expr), #expr)

template<class T> struct Buffer {
    T* p{};
    explicit Buffer(size_t count) { HIP_CHECK(hipMalloc(&p, sizeof(T)*count)); }
    ~Buffer() { if (p) (void)hipFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};
