#pragma once
#include "expert.hpp"

namespace moe {
struct Routing {
    ExpertIds ids;
    Words coefficients;
    float margin;
};

struct BlockResult {
    Routing routing;
    Words logits, latent;
    ExpertStages experts;
    Words mixture, normed, routed;
    Words sharedW1, sharedActivation, shared, sum;
    Words shortcut, sharedInput;
    bool bf16;
};

// Standalone probe, replaces the current storage of the supplied context.
Routing route(Context&, const Path& shaders, std::span<const uint32_t> logits,
              std::span<const uint32_t> bias);

// Holds exclusive use of the context's storage. Inputs are RMS-normalized
// FP32 words, already rounded and widened for the BF16 approximation.
class Block {
public:
    Block(Context&, const Path& shaders, const Path& factors, const Path& data, bool bf16);
    ~Block();
    BlockResult run(std::span<const uint32_t> shortcut, std::span<const uint32_t> sharedInput);
private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

void exportTrace(const BlockResult&, const Path& directory);
}
