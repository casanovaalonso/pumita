#include "moe.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace moe;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class Error, class F>
void rejects(F fn, const char* reason) {
    try { fn(); }
    catch (const Error& e) {
        if (std::string(e.what()).find(reason) != std::string::npos) return;
        throw;
    }
    throw std::runtime_error(std::string("Expected error: ") + reason);
}

Words readInput(const Path& path, bool bf16) {
    std::ifstream in(path, std::ios::binary);
    Words words(3072);
    if (bf16) {
        std::array<uint16_t, 3072> packed{};
        in.read(reinterpret_cast<char*>(packed.data()), sizeof(packed));
        std::transform(packed.begin(), packed.end(), words.begin(),
                       [](uint16_t h) { return uint32_t(h) << 16; });
    } else {
        in.read(reinterpret_cast<char*>(words.data()), 3072 * 4);
    }
    if (!in || in.peek() != EOF) throw std::runtime_error("Invalid input: " + path.string());
    return words;
}

uint32_t bits(float f) { return std::bit_cast<uint32_t>(f); }

void testRouter(Context& gpu, const Path& shaders) {
    Words logits(512, bits(0)), bias(512, bits(0));
    const auto tie = route(gpu, shaders, logits, bias);
    for (uint32_t i = 0; i < 10; ++i) require(tie.ids[i] == i, "Tie ordering");
    require(tie.margin == 0.f, "Tie margin");
    bias[20] = bits(1.f);
    const auto biased = route(gpu, shaders, logits, bias);
    require(biased.ids[0] == 20 && biased.ids[9] == 8, "Bias selection");
    for (auto c : biased.coefficients)
        require(std::abs(std::bit_cast<float>(c) - 0.316f) < 1e-5f, "Bias changed weights");

    // Even when all ranks are negative, highest score wins.
    for (uint32_t i = 0; i < 512; ++i) logits[i] = bits(float(i) / 512);
    std::fill(bias.begin(), bias.end(), bits(-2.f));
    const auto original = route(gpu, shaders, logits, bias);
    std::reverse(logits.begin(), logits.end());
    const auto reversed = route(gpu, shaders, logits, bias);
    for (uint32_t i = 0; i < 10; ++i) {
        require(original.ids[i] == 511-i && reversed.ids[i] == i, "Permutation routing");
        require(original.coefficients[i] == reversed.coefficients[i], "Permutation changed weights");
    }
    require(original.margin > 0 && reversed.margin == original.margin, "Permutation margin");
    logits[0] = bits(std::numeric_limits<float>::quiet_NaN());
    rejects<std::runtime_error>([&]{ route(gpu, shaders, logits, bias); }, "nonfinite");
    std::fill(logits.begin(), logits.end(), bits(-1000.f));
    rejects<std::runtime_error>([&]{ route(gpu, shaders, logits, bias); }, "zero score sum");
}

void checkSame(const BlockResult& a, const BlockResult& b) {
    require(a.shortcut == b.shortcut && a.sharedInput == b.sharedInput && a.bf16 == b.bf16 &&
            a.routed == b.routed && a.shared == b.shared && a.sum == b.sum &&
            a.mixture == b.mixture && a.latent == b.latent && a.normed == b.normed &&
            a.logits == b.logits && a.sharedW1 == b.sharedW1 &&
            a.sharedActivation == b.sharedActivation && a.routing.ids == b.routing.ids &&
            a.routing.coefficients == b.routing.coefficients && a.routing.margin == b.routing.margin &&
            a.experts.w1 == b.experts.w1 && a.experts.activation == b.experts.activation &&
            a.experts.w2 == b.experts.w2, "Export changed output");
}
}

int main(int argc, char** argv) {
    try {
        require(argc == 7, "Usage: block GPU BUILD REF DATA OUT MODE");
        Path build = argv[2], ref = argv[3], data = argv[4], out = argv[5];
        std::string mode = argv[6];
        require(mode == "fp32" || mode == "bf16", "Invalid mode");
        bool bf = mode == "bf16";
        require(!std::filesystem::exists(out), "OUT must be new");
        Context gpu(argv[1]);
        testRouter(gpu, build);
        Block layer(gpu, build, ref / "rotations", data, bf);
        std::filesystem::create_directories(out);
        Words s42, h42, s43, h43;
        for (std::string name : {"seed42", "seed43", "seed44", "zeros", "impulse", "saturation"}) {
            auto base = ref / mode / name / "inputs";
            auto s = readInput(base / "shortcut", bf), h = readInput(base / "shared_input", bf);
            auto result = layer.run(s, h);
            exportTrace(result, out / name);
            checkSame(result, layer.run(s, h));
            if (name == "seed42") { s42 = s; h42 = h; }
            if (name == "seed43") { s43 = s; h43 = h; }
        }
        auto a = layer.run(s42, h42), b = layer.run(s42, h43), c = layer.run(s43, h42);
        require(a.routed == b.routed && a.shared != b.shared, "Shared input independence");
        require(a.shared == c.shared && a.routed != c.routed, "Shortcut independence");
        rejects<std::invalid_argument>([&]{ layer.run(Words(1), h42); }, "3072");
        rejects<std::invalid_argument>([&]{ layer.run(s42, Words(1)); }, "3072");
        a.experts.w1.pop_back();
        rejects<std::invalid_argument>([&]{ exportTrace(a, out / "malformed"); }, "shape");
        require(!std::filesystem::exists(out / "malformed"), "Invalid trace published");
        std::cout << "block checks passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
