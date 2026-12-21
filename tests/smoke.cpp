#include "vk_context.hpp"

#include <cmath>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template <typename Exception, typename F>
void require_throws(F&& f, const char* message) {
    try { f(); } catch (const Exception&) { return; }
    throw std::runtime_error(message);
}

void transform(std::vector<uint32_t>& data) {
    for (size_t i = 0; i < data.size(); ++i)
        data[i] = (data[i] ^ 0xa5a5a5a5u) + static_cast<uint32_t>(i);
}
}

int main(int argc, char** argv) {
    try {
        require(argc == 4, "usage: smoke <exact GPU name> <shader.spv> <fp32.spv>");
        Context ctx(argv[1]);
        require(ctx.isDiscrete(), "integrated GPU selected");
        require(elapsedTicks(0xfffffffe, 2, 32) == 4, "32 bit timestamp wrap");
        require(elapsedTicks(UINT64_MAX, 2, 64) == 3, "64 bit timestamp wrap");
        require(elapsedTicks(0, 0x100000003ULL, 32) == 3, "undefined high bits");
        require(ctx.deviceName() == std::string(argv[1]), "selected GPU name differs");
        std::cout << "GPU: " << ctx.deviceName() << " (discrete: " << ctx.isDiscrete() << ")\n";
        require_throws<std::logic_error>([&] { (void)ctx.readback(); }, "readback before upload must throw logic_error");
        require_throws<std::invalid_argument>([&] { ctx.upload(std::span<const uint32_t>{}); }, "empty upload must throw invalid_argument");

        for (size_t count : {size_t{1}, size_t{63}, size_t{64}, size_t{65}, size_t{129}, size_t{65537}}) {
            std::vector<uint32_t> expected(count);
            for (size_t i = 0; i < count; ++i)
                expected[i] = static_cast<uint32_t>(i * 0x9e3779b9u) ^ (i % 2 ? 0xffffffffu : 0u);
            ctx.upload(std::span<const uint32_t>(expected));
            require_throws<std::invalid_argument>([&] { ctx.dispatchGroups(argv[2], 1, 0, {1}); }, "zero batch accepted");
            require_throws<std::invalid_argument>([&] { ctx.dispatchGroups(argv[2], 1, 1, {}); }, "empty push constants accepted");
            require_throws<std::invalid_argument>([&] { ctx.dispatch(argv[2], 0); }, "empty dispatch accepted");
            require_throws<std::invalid_argument>([&] { ctx.dispatch(argv[2], uint32_t(count+1)); }, "oversized dispatch accepted");
            require(ctx.readback() == expected, "readback after upload differs");
            for (int repeat = 0; repeat < 2; ++repeat) {
                const double elapsed = ctx.dispatch(argv[2]);
                require(std::isfinite(elapsed) && elapsed >= 0.0, "invalid GPU duration");
                transform(expected);
                require(ctx.readback() == expected, "shader output differs");
            }
        }
        std::vector<uint32_t> pairs(260);
        for (size_t i = 0; i < pairs.size(); i += 4) {
            pairs[i] = 0x4b800000u;     // 2^24
            pairs[i+1] = 0x3f800000u;   // 1 rounds away in FP32
            pairs[i+2] = 0xcb800000u;   // -2^24
            pairs[i+3] = 0x3f000000u;   // 0.5
        }
        ctx.upload(pairs);
        ctx.dispatch(argv[3]);
        for (size_t i = 0; i < pairs.size(); i += 4) pairs[i] = 0x3f000000u;
        require(ctx.readback() == pairs, "FP32 accumulation mismatch");
        ctx.dispatch(argv[2]);
        ctx.dispatch(argv[2]);
        transform(pairs);
        transform(pairs);
        require(ctx.readback() == pairs, "consecutive dispatches differ");
        const std::vector<uint32_t> patch{99, 23};
        ctx.update(3, patch);
        require(ctx.readback(3, 2) == patch, "partial copy");
        require_throws<std::out_of_range>([&] { ctx.update(259, patch); }, "write past end");
        require_throws<std::out_of_range>([&] { ctx.readback(259, 2); }, "read past end");
        // Use the tiny shader binary as a bank of individual words.
        const auto n = static_cast<uint32_t>(std::filesystem::file_size(argv[2]) / 4);
        std::vector<uint32_t> words(n);
        std::ifstream input(argv[2], std::ios::binary);
        require(bool(input.read(reinterpret_cast<char*>(words.data()), 4*n)), "fixture read failed");
        ctx.loadRecords(argv[2], 1, n);
        const std::vector<uint32_t> ids{n-1, 0, n/2};
        ctx.gatherRecords(257, ids);
        require(ctx.readback(257, 3) == std::vector<uint32_t>{words.back(), words.front(), words[n/2]},
                "gather order or bounds");
        require_throws<std::out_of_range>([&] { ctx.gatherRecords(258, ids); }, "gather past end");
        require_throws<std::out_of_range>([&] { ctx.gatherRecords(0, std::vector<uint32_t>{n}); }, "bad source ID");
        std::cout << "Smoke test passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Smoke test failed: " << e.what() << '\n';
        return 1;
    }
}
