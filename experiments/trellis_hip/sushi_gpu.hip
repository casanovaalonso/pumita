// Host adapter for the Sushi PAIR1 search. See sushi_pair.hpp for the
// upstream MIT notice and source revision. Select the HIP device before
// the first call and keep it fixed for the lifetime of the DLL.
#include "common.hpp"
#include "sushi_pair.hpp"
#include <cstdio>
#include <cstring>
#include <mutex>
#include <vector>

namespace {
static_assert(sizeof(unsigned) == 4 && sizeof(unsigned short) == 2 && sizeof(float2) == 8);

// expandScalar followed by packStates keeps exactly the low 4/5 bits
// of each pair. The first bit goes into bit 31 of a little-endian word.
void pack_tile(const unsigned short* cw, unsigned short* packed) {
    unsigned words[18]{};
    for (unsigned j = 0, pos = 0; j < 128; ++j) {
        const unsigned k = 4 + (j & 1);
        const unsigned value = cw[j] & ((1u << k) - 1);
        const unsigned left = 32 - (pos & 31);
        if (k <= left) {
            words[pos / 32] |= value << (left - k);
        } else {
            words[pos / 32] |= value >> (k - left);
            words[pos / 32 + 1] = value << (32 - (k - left));
        }
        pos += k;
    }
    std::memcpy(packed, words, sizeof(words));
}

struct Workspace {
    // Bound the traceback allocation to 96 MiB even for very large batches.
    static constexpr unsigned capacity = 256;
    std::vector<float2> lut;
    unsigned perm[256];
    std::vector<float> x;
    std::vector<unsigned short> cw;
    Buffer<float2> d_lut{65536};
    Buffer<float> d_x{capacity * 256};
    Buffer<unsigned short> d_cw{capacity * 128};
    Buffer<unsigned char> d_back{capacity * sushi_pair_scratch_bytes};
    int device;

    Workspace() : lut(65536), x(capacity * 256), cw(capacity * 128) {
        HIP_CHECK(hipGetDevice(&device));
        FILE* file = nullptr;
        if (fopen_s(&file, "sushi_lut.bin", "rb"))
            throw std::runtime_error("cannot open sushi_lut.bin in the working directory");
        const bool ok = std::fread(lut.data(), sizeof(float2), 65536, file) == 65536 &&
                        std::fread(perm, sizeof(unsigned), 256, file) == 256 &&
                        std::fgetc(file) == EOF && !std::ferror(file);
        std::fclose(file);
        if (!ok) throw std::runtime_error("invalid sushi_lut.bin length");
        bool seen[256]{};
        for (unsigned p : perm) {
            if (p >= 256 || seen[p]) throw std::runtime_error("invalid tensorCorePerm");
            seen[p] = true;
        }
        HIP_CHECK(hipMemcpy(d_lut.p, lut.data(), 65536 * sizeof(float2), hipMemcpyHostToDevice));
    }

    void run(const float* input, unsigned short* packed, float* rec, unsigned n) {
        for (unsigned i = 0; i < n; ++i)
            for (unsigned j = 0; j < 256; ++j)
                x[256 * i + j] = input[256 * i + perm[j]];
        HIP_CHECK(hipMemcpy(d_x.p, x.data(), n * 256 * sizeof(float), hipMemcpyHostToDevice));
        sushi_pair<<<n, sushi_pair_threads>>>(d_x.p, d_lut.p, d_cw.p, d_back.p);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipMemcpy(cw.data(), d_cw.p, n * 128 * sizeof(unsigned short), hipMemcpyDeviceToHost));
        for (unsigned i = 0; i < n; ++i) {
            const auto* tile = cw.data() + i * 128;
            pack_tile(tile, packed + i * 36);
            for (unsigned j = 0; j < 128; ++j) {
                const float2 pair = lut[tile[j]];
                rec[i * 256 + perm[2 * j]] = pair.x;
                rec[i * 256 + perm[2 * j + 1]] = pair.y;
            }
        }
    }
};
} // namespace

// All buffers are on the host. Input and reconstruction are contiguous
// [count,16,16] row-major tiles. The packed output is [count,36] u16.
#ifndef __HIP_DEVICE_COMPILE__
extern "C" __declspec(dllexport)
int sushi_tiles(const float* input, unsigned short* packed_out, float* rec, unsigned count) {
    if (!count) return 0;
    if (!input || !packed_out || !rec) return 1;
    try {
        static std::mutex lock;
        std::lock_guard<std::mutex> guard(lock);
        static Workspace ws;
        int device;
        HIP_CHECK(hipGetDevice(&device));
        if (device != ws.device) throw std::runtime_error("HIP device changed after initialization");
        while (count) {
            const unsigned n = count < Workspace::capacity ? count : Workspace::capacity;
            ws.run(input, packed_out, rec, n);
            input += n * 256;
            packed_out += n * 36;
            rec += n * 256;
            count -= n;
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "sushi_tiles: %s\n", e.what());
        return 2;
    }
}
#endif
