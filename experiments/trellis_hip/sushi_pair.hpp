#pragma once
// HIP adaptation of src/bento/codecs/{pair_search,encode_common}.zig from
// https://github.com/beamivalice/sushi/tree/28daacddf390e6a8be8b6a2a53c8b18a101247b7
//
// MIT License
//
// Copyright (c) 2026 Theinruj Toranavikrai
// Copyright (c) 2026 David Dalcu
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

// PAIR1 K2.25 (n=36), W16, pin_pass=64 pairs, i8_aware=off.
// One block per tile. The input already follows tensorCorePerm. Output is
// the 128 full pair windows, before expandScalar and bit packing.
inline constexpr unsigned sushi_pair_threads = 1024;
inline constexpr size_t sushi_pair_scratch_bytes = 64 * (2048 + 4096);

namespace sushi_pair_detail {
constexpr float limit = 65504.0f;

// n=36 alternates 4 and 5 fresh bits per pair. Group the 16-bit windows
// by their low (16 - next_k) bits. Lane t owns all windows ending in t
// (ten low bits), so the same 64 LUT entries serve both step shapes.
template<unsigned K>
__device__ __forceinline__ void step(const float2 (&weights)[64], float x0, float x1,
                                     const __half* prev, __half* next, unsigned char* back) {
    constexpr unsigned edge_bits = 16 - (9 - K);
    constexpr unsigned groups = (1u << edge_bits) / sushi_pair_threads;
    constexpr unsigned candidates = 64 / groups;
    #pragma unroll
    for (unsigned g = 0; g < groups; ++g) {
        const unsigned edge = threadIdx.x + sushi_pair_threads * g;
        float best = limit;
        unsigned winner = 0;
        #pragma unroll
        for (unsigned a = 0; a < candidates; ++a) {
            const unsigned word = (a << edge_bits) | edge;
            const float2 w = weights[a * groups + g];
            const float d0 = w.x - x0;
            const float d1 = w.y - x1;
            const float err = fmaf(d1, d1, fmaf(d0, d0, __half2float(prev[word >> K])));
            if (err < best) {
                best = err;
                winner = a;
            }
        }
        next[edge] = __float2half_rn(best);
        back[edge] = static_cast<unsigned char>(winner);
    }
}

// Nonnegative binary16 bit patterns sort in value order. The low bits
// break ties by edge index and select zero when every cost saturates.
__device__ __forceinline__ unsigned closing_key(const __half* costs) {
    unsigned key = ~0u;
    #pragma unroll
    for (unsigned g = 0; g < 4; ++g) {
        const unsigned i = threadIdx.x + sushi_pair_threads * g;
        const unsigned bits = __half_as_ushort(costs[i]);
        key = min(key, (bits << 12) | i);
    }
    return key;
}
} // namespace sushi_pair_detail

__global__ void __launch_bounds__(sushi_pair_threads)
sushi_pair(const float* x, const float2* lut, unsigned short* cw, unsigned char* scratch) {
    using namespace sushi_pair_detail;
    const unsigned tid = threadIdx.x;
    const size_t tile = blockIdx.x;
    x += 256 * tile;
    cw += 128 * tile;
    scratch += sushi_pair_scratch_bytes * tile;
    __shared__ __half even[2048], odd[4096];
    __shared__ unsigned closing, pin;

    float2 weights[64];
    #pragma unroll
    for (unsigned a = 0; a < 64; ++a)
        weights[a] = lut[tid + sushi_pair_threads * a];
    if (tid == 0) {
        closing = ~0u;
        pin = 0;
    }
    __syncthreads();

    #pragma unroll 1
    for (unsigned pass = 0; pass < 2; ++pass) {
        // A zero predecessor implements the initial d0*d0. On the second
        // pass only the pinned predecessor can beat the strict cost limit.
        #pragma unroll
        for (unsigned g = 0; g < 4; ++g) {
            const unsigned i = tid + sushi_pair_threads * g;
            odd[i] = __float2half_rn(pass && i != pin ? limit : 0.0f);
        }
        __syncthreads();

        #pragma unroll 1
        for (unsigned j = 0; j < 64; ++j) {
            const unsigned row = pass ? j : (j + 32) & 63;
            unsigned char* back = scratch + row * 6144;
            const float* t = x + 4 * row;
            step<4>(weights, t[0], t[1], odd, even, back);
            __syncthreads();
            step<5>(weights, t[2], t[3], even, odd, back + 2048);
            __syncthreads();
        }
        if (pass == 0) {
            unsigned key = closing_key(odd);
            for (unsigned mask = 16; mask; mask >>= 1)
                key = min(key, __shfl_xor(key, mask, 32));
            if ((tid & 31) == 0) atomicMin(&closing, key);
            __syncthreads();
        }
        if (tid == 0) {
            // Pass zero ends at pair 63. Recover only the predecessor
            // of pair 0. Pass one starts and ends at this same pin.
            unsigned edge = pass ? pin : closing & 4095;
            #pragma unroll 1
            for (int j = pass ? 63 : 31; j >= 0; --j) {
                const unsigned char* back = scratch + j * 6144;
                const unsigned hi = (unsigned(back[2048 + edge]) << 12) | edge;
                edge = hi >> 5;
                const unsigned lo = (unsigned(back[edge]) << 11) | edge;
                edge = lo >> 4;
                if (pass) {
                    cw[2 * j + 1] = static_cast<unsigned short>(hi);
                    cw[2 * j] = static_cast<unsigned short>(lo);
                }
            }
            pin = edge;
        }
        __syncthreads();
    }
}
