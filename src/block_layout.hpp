#pragma once
#include "expert_internal.hpp"

namespace moe::detail {
constexpr uint32_t dim = 3072, candidates = 512;
constexpr uint32_t stride = rtr2::recordBytes / 4;
struct LayerSpec {
    uint32_t id, bytes, seed1, seed2;
    const char *bankFile, *tableFile, *shaderPrefix;
};
inline constexpr LayerSpec layer5{5, rtr2::recordBytes, 4189132692u, 970585288u,
    "experts_layer_05.bin", "codebooks/rtr2.f16.bin", "bench_"};
inline constexpr LayerSpec layer7{7, 1779200, 530987878u, 1769518259u,
    "experts_layer_07.bin", "codebooks/rtr2p25.f16.bin", "bench7_"};

struct BlockLayout {
    Arena arena;
    // Keep diagnostic outputs together so readback excludes the weight tensors.
    uint32_t shortcut = arena.reserveWords(dim), sharedInput = arena.reserveWords(dim);
    uint32_t logits = arena.reserveWords(candidates), ids = arena.reserveWords(21);
    uint32_t z = arena.reserveWords(latentSize), mix = arena.reserveWords(latentSize);
    uint32_t normed = arena.reserveWords(latentSize), routed = arena.reserveWords(dim);
    uint32_t sharedW1 = arena.reserveWords(hidden), sharedAct = arena.reserveWords(hidden);
    uint32_t shared = arena.reserveWords(dim), sum = arena.reserveWords(dim);
    ExpertPass pass;
    uint32_t readWords;
    Rotation lmFirst, lmSecond;
    uint32_t records, table, lmTable, gate, bias, down, norm, up, lm1, lm2;

    BlockLayout(const Path& factors, const Path& data, bool inlineRecords, LayerSpec spec = layer5)
        : pass(arena, factors),
          readWords(static_cast<uint32_t>(arena.words.size())),
          lmFirst(arena, factors, dim, spec.seed1, 1),
          lmSecond(arena, factors, hidden, spec.seed2, 1) {
        arena.words.reserve(16000000);
        records = inlineRecords ? arena.reserveWords(experts * spec.bytes / 4) : 0;
        table = arena.load(data / spec.tableFile, 2048);
        lmTable = arena.load(data / "codebooks/lm8.f16.bin", 128);
        auto load = [&](const std::string& name, uint32_t count) {
            return arena.load(data / ("layers." + std::to_string(spec.id) + "." + name), count);
        };
        gate = load("gate.weight", candidates * dim / 2);
        bias = load("router_biases", candidates);
        requireFinite(std::span(arena.words).subspan(bias, candidates), "router bias");
        down = load("routed_expert_down_proj.weight", latentSize * dim / 2);
        norm = load("routed_expert_norm.weight", latentSize / 2);
        up = load("routed_expert_up_proj.weight", dim * latentSize / 2);
        lm1 = load("shared_experts.w1.weight.codes", hidden * dim / 4);
        load("shared_experts.w1.weight.scales", hidden / 2);
        lm2 = load("shared_experts.w2.weight.codes", dim * hidden / 4);
        load("shared_experts.w2.weight.scales", dim / 2);
    }
};
}
