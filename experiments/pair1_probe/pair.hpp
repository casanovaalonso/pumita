#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
using U = unsigned;
void check(hipError_t e) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "%s\n", hipGetErrorString(e));
        std::exit(1);
    }
}
template<class T> struct Buffer {
    T* p{};
    explicit Buffer(size_t n) { check(hipMalloc(&p, n*sizeof(T))); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { check(hipFree(p)); }
};

struct Rate { U mul, a, b; };
__device__ half2 decode(U state, Rate r) {
    U v = state*r.mul;
    U a = v&r.a, b = __builtin_rotateleft32(v,3)&r.b;
    auto lo = __halves2half2(__ushort_as_half(a), __ushort_as_half(b));
    auto hi = __halves2half2(__ushort_as_half(a>>16), __ushort_as_half(b>>16));
    return __hmul2(__hadd2(lo,hi), __float2half2_rn(4096.f));
}
