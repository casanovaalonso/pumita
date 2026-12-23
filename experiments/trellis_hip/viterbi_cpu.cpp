// Independent exhaustive state DP. Keep all 4096 costs and full parent IDs.
// Build with clang++ -O2 -mfma -ffp-contract=off -shared viterbi_cpu.cpp.
#include <cmath>
#include <limits>
#include <vector>

namespace {
constexpr float inf = std::numeric_limits<float>::infinity();

int solve(const float* x, const float* diagonal, const float* levels,
          float scale, int start, bool warmup, bool circular, unsigned* words) {
    std::vector<float> prev(4096, inf), next(4096);
    std::vector<unsigned short> parents(64 * 4096);
    if (warmup) {
        for (int s = 0; s < 1024; ++s) prev[s] = 0;
    } else {
        prev[start] = 0;
    }
    for (int t = 0; t < 64; ++t) {
        const int j = (t + (warmup ? 32 : 0)) % 64;
        for (int s = 0; s < 4096; ++s) {
            // Compare predecessors before adding the shared edge cost.
            // Adding first can create extra ties due to FP32 rounding.
            int best = s >> 2;
            for (int p = best + 1024; p < 4096; p += 1024)
                if (prev[p] < prev[best]) best = p;
            parents[4096*t + s] = best;
            const float d = std::fma(-scale, levels[s], x[j]);
            next[s] = std::fma(d*d, diagonal[j], prev[best]);
        }
        next.swap(prev);
    }
    int winner = -1;
    for (int low = 0; low < 1024; ++low) {
        if (circular && !warmup && low != start) continue;
        for (int s = low; s < 4096; s += 1024)
            if (winner < 0 || prev[s] < prev[winner]) winner = s;
    }
    for (int t = 63; t >= (warmup ? 32 : 0); --t) {
        if (!warmup) words[t/16] |= unsigned(winner & 3) << (2*(t%16));
        winner = parents[4096*t + winner];
    }
    return winner & 1023;
}
}

extern "C" __declspec(dllexport)
void cpu_path(const float* x, const float* diagonal, const float* levels,
              unsigned* words, unsigned trial, unsigned circular) {
    float energy = 0;
    for (int j = 0; j < 64; ++j) energy = std::fma(x[j], x[j], energy);
    const float scale = std::sqrt(energy / 64) * (0.8f + 0.2f * trial);
    const int pin = circular ? solve(x, diagonal, levels, scale, 0, true, true, nullptr) : 0;
    for (int i = 0; i < 4; ++i) words[i] = 0;
    solve(x, diagonal, levels, scale, pin, false, circular, words);
}
