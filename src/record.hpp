#pragma once

#include <bit>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace rtr2 {
#ifdef RTR2P25
inline constexpr std::size_t codeBytes = 884736;
#else
inline constexpr std::size_t codeBytes = 786432;
#endif
inline constexpr std::size_t w2Offset = codeBytes + 8192;
inline constexpr std::size_t w2ScalesOffset = w2Offset + codeBytes;
inline constexpr std::size_t recordBytes = w2ScalesOffset + 1536;

struct Matrix {
    std::span<const std::uint32_t> codes;
    std::span<const std::uint32_t> scales;
    std::uint32_t rows;
    std::uint32_t cols;
};
struct Record { Matrix w1, w2; };

// Keep the owner returned by readRecord alive while using either matrix.
template<std::ranges::range R> requires (!std::ranges::borrowed_range<R>)
Record view(R&&) = delete;

inline Record view(std::span<const std::uint32_t> words) {
    if (words.size_bytes() != recordBytes)
        throw std::invalid_argument("invalid RTR2 record size");
    return {{words.subspan(0, codeBytes / 4), words.subspan(codeBytes / 4, 8192 / 4), 4096, 768},
            {words.subspan(w2Offset / 4, codeBytes / 4),
             words.subspan(w2ScalesOffset / 4, 1536 / 4), 768, 4096}};
}

inline std::vector<std::uint32_t> readRecord(const std::filesystem::path& path, std::uint32_t id) {
    if (id >= 512) throw std::out_of_range("RTR2 expert ID out of range");
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot open RTR2 bank");
    file.seekg(static_cast<std::streamoff>(id) * static_cast<std::streamoff>(recordBytes));
    if (!file) throw std::runtime_error("cannot seek RTR2 bank");
    std::vector<std::uint32_t> words(recordBytes / 4);
    if (!file.read(reinterpret_cast<char*>(words.data()), static_cast<std::streamsize>(recordBytes)))
        throw std::runtime_error("truncated RTR2 record " + std::to_string(id));
    if constexpr (std::endian::native == std::endian::big) {
        for (auto& x : words)
            x = ((x & 0x000000ffu) << 24) | ((x & 0x0000ff00u) << 8) |
                ((x & 0x00ff0000u) >> 8) | ((x & 0xff000000u) >> 24);
    }
    return words;
}
} // namespace rtr2
