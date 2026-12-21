#include "expert_internal.hpp"

namespace moe {
using namespace detail;

Words rotate(Context& gpu, const Path& shaders, const Path& factors, uint32_t seed,
             std::span<const uint32_t> input) {
    if (input.size() > hidden) throw std::invalid_argument("Rotation too large");
    requireFinite(input, "rotate input");
    const auto dim = static_cast<uint32_t>(input.size());
    Arena arena;
    const auto src = arena.append(input);
    Rotation op(arena, factors, dim, seed, 1);
    gpu.upload(arena.words);
    op.run(gpu, shaders, src, 1);
    return slice(gpu.readback(), op.dst, dim, "rotation");
}

Words activate(Context& gpu, const Path& shaders, std::span<const uint32_t> input, bool bf16) {
    if (input.size() != hidden) throw std::invalid_argument("Expected 4096 activation inputs");
    requireFinite(input, "activation input");
    Arena arena;
    const auto src = arena.append(input);
    const auto dst = arena.reserveWords(hidden);
    gpu.upload(arena.words);
    activation(gpu, shaders, src, dst, hidden, bf16);
    return slice(gpu.readback(), dst, hidden, "activation");
}

ExpertStages runExperts(Context& gpu, const Path& shaders, const Path& factors, const Path& data,
                        const ExpertIds& ids, std::span<const uint32_t> latent, bool bf16) {
    if (latent.size() != latentSize || std::set(ids.begin(), ids.end()).size() != experts)
        throw std::invalid_argument("Expected a 768-vector and ten distinct expert IDs");
    requireFinite(latent, "latent");
    Arena arena;
    arena.words.reserve(experts * rtr2::recordBytes / 4 + 256 * 1024);
    const auto src = arena.append(latent);
    const auto table = arena.load(data / "codebooks/rtr2.f16.bin", 2048);
    const auto records = static_cast<uint32_t>(arena.words.size());
    for (auto id : ids) {
        const auto raw = rtr2::readRecord(data / "experts_layer_05.bin", id);
        arena.append(raw);
    }
    ExpertPass pass(arena, factors);
    gpu.upload(arena.words);
    pass.run(gpu, shaders, src, records, table, bf16);
    return pass.read(gpu.readback());
}
}
