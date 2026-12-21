#include "vk_context.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <iostream>

namespace {
constexpr uint32_t candidates = 512;
constexpr uint32_t selected = 10;
constexpr uint32_t ids = 2 * candidates;
constexpr uint32_t coefficients = ids + selected;
constexpr uint32_t margin = coefficients + selected;
constexpr uint32_t nanBits = 0x7fc00000u;
constexpr uint32_t zeroSum = std::bit_cast<uint32_t>(-1.f);
using Input = std::array<uint32_t, margin + 1>;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

std::vector<uint32_t> dispatch(Context& ctx, const char* shader, Input input) {
    // Poison the output slots so a missing write is detected.
    for (uint32_t slot = ids; slot <= margin; ++slot) input[slot] = 0xffffffffu;
    ctx.upload(input);
    ctx.dispatchGroups(shader, 1, 1, {0, candidates, ids, coefficients, margin});
    return ctx.readback(ids, 2 * selected + 1);
}

void checkRejected(Context& ctx, const char* shader, const Input& input, uint32_t sentinel) {
    const auto output = dispatch(ctx, shader, input);
    require(output.back() == sentinel, "router did not report the expected invalid margin");
    for (uint32_t i = 0; i < selected; ++i) {
        require(output[i] == i, "router did not write safe distinct IDs");
        require(output[selected + i] == 0u, "router did not write zero coefficients");
    }
}
}

int main(int argc, char** argv) {
    try {
        require(argc == 3, "usage: router_shader <exact GPU name> <router.spv>");
        Context ctx(argv[1]);
        require(ctx.isDiscrete() && ctx.deviceName() == argv[1], "unexpected GPU");
        const char* shader = argv[2];
        Input input{};
        input[candidates + 511] = std::bit_cast<uint32_t>(1.f);
        const auto output = dispatch(ctx, shader, input);
        require(output[0] == 511u, "finite bias did not affect ranking");
        require(output.back() == 0u, "wrong finite tie margin");
        for (uint32_t i = 1; i < selected; ++i)
            require(output[i] == i - 1, "wrong finite tie order");
        for (uint32_t i = 0; i < selected; ++i)
            require(std::abs(std::bit_cast<float>(output[selected + i]) - 0.316f) < 1e-6f,
                    "wrong finite coefficient");

        for (uint32_t offset : {0u, candidates}) {
            for (uint32_t bits : {nanBits, 0x7f800000u, 0xff800000u}) {
                Input invalid = input;
                invalid[offset + 510] = bits;
                checkRejected(ctx, shader, invalid, nanBits);
            }
        }

        for (uint32_t i = 0; i < candidates; ++i)
            input[i] = std::bit_cast<uint32_t>(-1000.f);
        checkRejected(ctx, shader, input, zeroSum);
        std::cout << "Router shader passed on " << ctx.deviceName() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Router shader failed: " << e.what() << '\n';
        return 1;
    }
}
