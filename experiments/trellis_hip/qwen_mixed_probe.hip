// Diagnostic Q4 down projection. One gfx1201 wave packs 64 unrotated weights.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

namespace {
__device__ unsigned code(float x, float scale) {
    // Round the quotient to FP32 before ties-to-even integer rounding.
    const float q = float(double(x) / double(scale));
    return unsigned(int(__builtin_rintf(fminf(7.f, fmaxf(-8.f, q)))) + 8);
}

__global__ void pack_q4(const float* input, unsigned char* output, int* invalid) {
    const unsigned lane = threadIdx.x;
    const size_t block = blockIdx.x;
    const float a = input[64 * block + 2 * lane];
    const float b = input[64 * block + 2 * lane + 1];
    if (__any(!__builtin_isfinite(a) || !__builtin_isfinite(b))) {
        if (!lane) atomicExch(invalid, 1);
        return;
    }
    float lo = fminf(0.f, fminf(a, b));
    float hi = fmaxf(0.f, fmaxf(a, b));
    for (int bit = 16; bit; bit >>= 1) {
        lo = fminf(lo, __shfl_xor(lo, bit, 32));
        hi = fmaxf(hi, __shfl_xor(hi, bit, 32));
    }
    const float raw = fmaxf(-lo * 0.125f, float(double(hi) / 7.0));
    const __half h = __float2half_rn(lo == hi ? 1.f : fmaxf(raw, 0x1p-24f));
    const unsigned bits = __half_as_ushort(h);
    if (!bits || bits >= 0x7c00u) {
        if (!lane) atomicExch(invalid, 1);
        return;
    }
    auto* out = output + 34 * block;
    if (!lane) {
        out[0] = bits & 255u;
        out[1] = bits >> 8;
    }
    const float scale = __half2float(h);
    out[2 + lane] = code(a, scale) | (code(b, scale) << 4);
}
} // namespace

#ifndef __HIP_DEVICE_COMPILE__
extern "C" __declspec(dllexport) int __stdcall qwen_pack_q4(
        const float* host, unsigned char* packed, int blocks) {
    if (!host || !packed || blocks <= 0) return -1;
    const size_t in_bytes = size_t(blocks) * 64 * sizeof(float);
    const size_t out_bytes = size_t(blocks) * 34;
    float* input = nullptr;
    unsigned char* output = nullptr;
    int* invalid = nullptr;
    int failed = 0;
    hipError_t rc = hipMalloc(&input, in_bytes);
    if (rc == hipSuccess) rc = hipMalloc(&output, out_bytes);
    if (rc == hipSuccess) rc = hipMalloc(&invalid, sizeof(int));
    if (rc == hipSuccess) rc = hipMemset(invalid, 0, sizeof(int));
    if (rc == hipSuccess) rc = hipMemcpy(input, host, in_bytes, hipMemcpyHostToDevice);
    if (rc == hipSuccess) {
        pack_q4<<<blocks, 32>>>(input, output, invalid);
        rc = hipGetLastError();
    }
    if (rc == hipSuccess) rc = hipStreamSynchronize(nullptr);
    if (rc == hipSuccess) rc = hipMemcpy(&failed, invalid, sizeof(int), hipMemcpyDeviceToHost);
    if (rc == hipSuccess && !failed) rc = hipMemcpy(packed, output, out_bytes, hipMemcpyDeviceToHost);
    auto release = [&](void* p) {
        if (!p) return;
        const hipError_t status = hipFree(p);
        if (rc == hipSuccess) rc = status;
    };
    release(invalid);
    release(output);
    release(input);
    return rc != hipSuccess ? int(rc) : (failed ? -2 : 0);
}

#endif
