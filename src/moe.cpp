#include "moe.hpp"
#include "block_layout.hpp"

namespace moe {
using namespace detail;
namespace {
Routing selectExperts(Context& gpu, const Path& shaders, uint32_t logits, uint32_t bias, uint32_t ids) {
    gpu.dispatchGroups(shaders / "router.spv", 1, 1, {logits, bias, ids, ids+10, ids+20});
    auto raw = gpu.readback(ids, 21);
    if (std::bit_cast<float>(raw[20]) == -1.f)
        throw std::runtime_error("Router zero score sum: sigmoid underflow");
    Routing result;
    std::copy_n(raw.begin(), experts, result.ids.begin());
    if (*std::max_element(result.ids.begin(), result.ids.end()) >= candidates ||
        std::set(result.ids.begin(), result.ids.end()).size() != experts)
        throw std::runtime_error("Router returned invalid IDs");
    result.coefficients = slice(raw, 10, 10, "router coefficients");
    result.margin = std::bit_cast<float>(raw[20]);
    double total = 0;
    for (auto bits : result.coefficients) {
        float value = std::bit_cast<float>(bits);
        if (value < 0) throw std::runtime_error("Negative router coefficient");
        total += value;
    }
    if (std::abs(total - 3.16) > 1e-5 || !std::isfinite(result.margin) || result.margin < 0)
        throw std::runtime_error("Invalid router sum or margin");
    return result;
}
}

Routing route(Context& gpu, const Path& shaders, std::span<const uint32_t> logits,
              std::span<const uint32_t> bias) {
    if (logits.size() != candidates || bias.size() != candidates)
        throw std::invalid_argument("Expected 512 logits and biases");
    requireFinite(logits, "logits");
    requireFinite(bias, "bias");
    Arena a;
    auto x = a.append(logits);
    auto b = a.append(bias);
    auto dst = a.reserveWords(21);
    gpu.upload(a.words);
    return selectExperts(gpu, shaders, x, b, dst);
}

struct Block::Impl : BlockLayout {
    Context& gpu;
    Path shaders;
    bool bf16;
    uint64_t generation;
    Impl(Context& context, const Path& binaries, const Path& factors, const Path& data, bool low)
        : BlockLayout(factors, data, true), gpu(context), shaders(binaries), bf16(low) {
        gpu.upload(arena.words);
        Words{}.swap(arena.words);
        gpu.loadRecords(data / "experts_layer_05.bin", stride, candidates);
        generation = gpu.generation();
    }

    BlockResult run(std::span<const uint32_t> x, std::span<const uint32_t> y) {
        if (generation != gpu.generation()) throw std::logic_error("Block storage replaced");
        if (x.size() != dim || y.size() != dim) throw std::invalid_argument("Expected two 3072-vectors");
        requireFinite(x, "shortcut");
        requireFinite(y, "shared_input");
        gpu.update(shortcut, x);
        gpu.update(sharedInput, y);
        const auto dense = shaders / "dense.spv", combine = shaders / "combine.spv";
        gpu.dispatchGroups(dense, candidates, 1, {gate, shortcut, logits, dim, 0});
        auto routing = selectExperts(gpu, shaders, logits, bias, ids);
        gpu.gatherRecords(records, routing.ids);
        gpu.dispatchGroups(dense, latentSize, 1, {down, shortcut, z, dim, bf16});
        pass.run(gpu, shaders, z, records, table, bf16);
        gpu.dispatchGroups(combine, latentSize / 128, 1, {0, pass.w2, ids+10, mix, bf16});
        gpu.dispatchGroups(combine, 1, 1, {1, mix, norm, normed, bf16});
        gpu.dispatchGroups(dense, dim, 1, {up, normed, routed, latentSize, bf16});

        lmFirst.run(gpu, shaders, sharedInput, 1);
        gpu.dispatchGroups(shaders / "gemv.spv", hidden, 1, {lm1, lmTable, lmFirst.dst, sharedW1, 2, bf16});
        gpu.dispatchGroups(shaders / "activate.spv", hidden / 64, 1,
                           {sharedW1, sharedAct, hidden, bf16 ? 2u : 0u});
        lmSecond.run(gpu, shaders, sharedAct, 1);
        gpu.dispatchGroups(shaders / "gemv.spv", dim, 1, {lm2, lmTable, lmSecond.dst, shared, 3, bf16});
        gpu.dispatchGroups(combine, dim / 128, 1, {2, routed, shared, sum, 0});

        const auto out = gpu.readback(0, readWords);
        return {routing, slice(out, logits, candidates, "logits"), slice(out, z, latentSize, "latent"),
                pass.read(out), slice(out, mix, latentSize, "mixture"), slice(out, normed, latentSize, "norm"),
                slice(out, routed, dim, "routed"), slice(out, sharedW1, hidden, "shared W1"),
                slice(out, sharedAct, hidden, "shared activation"), slice(out, shared, dim, "shared"),
                slice(out, sum, dim, "sum"), slice(out, shortcut, dim, "shortcut"),
                slice(out, sharedInput, dim, "shared input"), bf16};
    }
};

Block::Block(Context& gpu, const Path& shaders, const Path& factors, const Path& data, bool bf16)
    : impl(std::make_unique<Impl>(gpu, shaders, factors, data, bf16)) {}
Block::~Block() = default;
BlockResult Block::run(std::span<const uint32_t> shortcut, std::span<const uint32_t> sharedInput) {
    return impl->run(shortcut, sharedInput);
}
}
