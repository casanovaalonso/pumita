#include "vk_context.hpp"

#include <array>
#include <fstream>
#include <iostream>

int main(int argc, char** argv) {
    try {
        if (argc != 6) {
            throw std::invalid_argument("usage: p7_vulkan <GPU> <SPV> <fixture> <output> <trellis|h64>");
        }
        Context ctx(argv[1]);
        std::cout << ctx.deviceName() << '\n';
        std::ifstream input(argv[3], std::ios::binary);
        std::array<uint32_t, 4> shape{};
        if (!input.read(reinterpret_cast<char*>(shape.data()), sizeof(shape))) {
            throw std::runtime_error("missing fixture header");
        }
        const auto [rows, cols, parameter, wordCount] = shape;
        const std::string mode(argv[5]);
        if (!rows || rows > 65535 || !cols || cols > 4096 || cols % 64 ||
            (mode != "h64" && mode != "trellis") ||
            (mode == "trellis" && parameter != 6 && parameter != 8 && parameter != 12)) {
            throw std::invalid_argument("invalid dispatch dimensions or codec");
        }
        const uint64_t n = uint64_t(rows) * cols;
        const uint64_t required = mode == "h64" ? 2 * n :
            n / 16 + (n / 64 + 1) / 2 + (1u << parameter) + cols + rows;
        if (wordCount != required) throw std::invalid_argument("wrong arena size");
        std::vector<uint32_t> arena(wordCount);
        if (!input.read(reinterpret_cast<char*>(arena.data()), 4ull * wordCount)) {
            throw std::runtime_error("truncated fixture");
        }
        ctx.upload(arena);
        uint32_t offset;
        uint32_t count;
        if (mode == "trellis") {
            const uint32_t table = (rows * cols / 16 + (rows * cols / 64 + 1) / 2);
            const uint32_t x = table + (1u << parameter);
            offset = x + cols;
            count = rows;
            ctx.dispatchGroups(argv[2], (rows + 63) / 64, 1,
                               {0, table, x, offset, cols, rows, (1u << parameter) - 1});
        } else if (mode == "h64") {
            offset = rows * cols;
            count = offset;
            ctx.dispatchGroups(argv[2], cols / 64, rows, {0, offset, cols, parameter});
        } else {
            throw std::invalid_argument("unknown fixture mode");
        }
        const auto result = ctx.readback(offset, count);
        std::ofstream output(argv[4], std::ios::binary);
        if (!output.write(reinterpret_cast<const char*>(result.data()), 4ull * count)) {
            throw std::runtime_error("output write failed");
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
