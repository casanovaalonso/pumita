#include "record.hpp"
#include "vk_context.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {
using Words = std::vector<uint32_t>;
#ifdef RTR2P25
constexpr uint32_t bitsPerPeriod = 9;
constexpr const char* bankName = "experts_layer_07.bin";
constexpr const char* tableName = "codebooks/rtr2p25.f16.bin";
#else
constexpr uint32_t bitsPerPeriod = 8;
constexpr const char* bankName = "experts_layer_05.bin";
constexpr const char* tableName = "codebooks/rtr2.f16.bin";
#endif

template<class T> concept CanViewTemporary = requires { rtr2::view(T{}); };
static_assert(!CanViewTemporary<Words>, "record view must not outlive temporary storage");
static_assert(!CanViewTemporary<std::array<uint32_t, 4>>);
void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

template<class Error, class F>
void rejects(F fn) {
    try { fn(); } catch (const Error&) { return; }
    throw std::runtime_error("invalid input accepted");
}

void testLayout(const std::filesystem::path& bank) {
    using namespace rtr2;
#ifdef RTR2P25
    static_assert(recordBytes == 1779200);
    constexpr size_t expectedCodeBytes = 884736;
#else
    static_assert(recordBytes == 1582592);
    constexpr size_t expectedCodeBytes = 786432;
#endif
    Words raw(recordBytes / 4);
    auto rec = view(raw);
    auto check = [&](const Matrix& m, size_t codes, size_t scales, size_t rows, size_t cols) {
        require(m.codes.data() == raw.data() + codes / 4 && m.codes.size_bytes() == expectedCodeBytes,
                "invalid code span");
        require(m.scales.data() == raw.data() + scales / 4 && m.scales.size_bytes() == rows * 2,
                "invalid scale span");
        require(m.rows == rows && m.cols == cols, "invalid dimensions");
    };
    check(rec.w1, 0, expectedCodeBytes, 4096, 768);
    check(rec.w2, expectedCodeBytes + 8192, 2 * expectedCodeBytes + 8192, 768, 4096);
    rejects<std::out_of_range>([&]{ readRecord(bank, 512); });
    raw.pop_back();
    rejects<std::invalid_argument>([&]{ view(raw); });
    rejects<std::runtime_error>([&]{ readRecord(bank.parent_path() / tableName, 0); });
}

float half(const uint32_t* words, uint32_t i) {
    const uint32_t h = (words[i / 2] >> ((i % 2) * 16)) & 65535;
    const int exponent = (h >> 10) & 31;
    if (exponent == 31) throw std::runtime_error("nonfinite FP16 value");
    const int fraction = h & 1023;
    float x = std::ldexp(float(exponent ? fraction + 1024 : fraction),
                         exponent ? exponent - 25 : -24);
    return (h & 32768) ? -x : x;
}

Words loadTable(const std::filesystem::path& path) {
    static_assert(std::endian::native == std::endian::little);
    Words table(2048);
    std::ifstream in(path, std::ios::binary);
    if (!in.read(reinterpret_cast<char*>(table.data()), 8192) || in.peek() != EOF)
        throw std::runtime_error("expected 4096 FP16 entries: " + path.string());
    return table;
}

void checkMatrix(Context& gpu, const std::filesystem::path& shader, const Words& table,
                 const rtr2::Matrix& m, const std::string& label, std::ostream* dump) {
    const uint32_t count = m.rows * m.cols;
    // One matrix per dispatch. Inputs followed by two disjoint output arrays.
    Words payload{m.cols};
    payload.insert(payload.end(), m.codes.begin(), m.codes.end());
    payload.insert(payload.end(), m.scales.begin(), m.scales.end());
    payload.insert(payload.end(), table.begin(), table.end());
    const size_t out = payload.size();
    payload.resize(out + 2 * count + 1, 0x7fc00000u);
    gpu.upload(payload);
    gpu.dispatch(shader, count);
    const auto result = gpu.readback();
    require(result.size() == payload.size() && result.back() == payload.back() &&
            std::equal(payload.begin(), payload.begin() + out, result.begin()),
            label + ": input or guard modified");
    const auto* indices = result.data() + out;
    const auto* weights = indices + count;
    std::array<float, 4096> lookup;
    for (uint32_t i = 0; i < lookup.size(); ++i) lookup[i] = half(table.data(), i);
    std::array<uint32_t, 32> shifts{};
    const auto* codes = m.codes.data();
    for (uint32_t row = 0; row < m.rows; ++row) {
        float scale = half(m.scales.data(), row);
        const uint32_t rowBits = m.cols / 4 * bitsPerPeriod;
        const auto* rowCodes = codes + row * (rowBits / 32);
        // Independent streaming decoder. Reset state at every row and
        // consume each symbol from the most significant end.
        uint32_t state = 0;
        uint32_t cursor = rowBits;
        for (uint32_t col = 0; col < m.cols; ++col) {
#ifdef RTR2P25
            constexpr std::array widths{2u, 2u, 2u, 3u};
            const uint32_t width = widths[col % widths.size()];
#else
            constexpr uint32_t width = 2;
#endif
            for (uint32_t bit = 0; bit < width; ++bit) {
                --cursor;
                state = (state * 2 + ((rowCodes[cursor / 32] >> (cursor % 32)) & 1)) % 4096;
            }
            const auto shift = cursor % 32;
            ++shifts[shift];
            const auto k = row * m.cols + col;
            const float expected = lookup[state] * scale;
            if (indices[k] != state || weights[k] != std::bit_cast<uint32_t>(expected)) {
                throw std::runtime_error(label + " row=" + std::to_string(row) +
                    " col=" + std::to_string(col) + " shift=" + std::to_string(shift) +
                    " index expected=" + std::to_string(state) + " got=" + std::to_string(indices[k]) +
                    " weight bits expected=" + std::to_string(std::bit_cast<uint32_t>(expected)) +
                    " got=" + std::to_string(weights[k]));
            }
        }
    }
    for (unsigned s = 0; s < shifts.size(); ++s) {
#ifdef RTR2P25
        const auto expected = count / 32;
#else
        const auto expected = s % 2 == 0 ? count / 16 : 0;
#endif
        require(shifts[s] == expected, label + ": unexpected coverage at shift " + std::to_string(s));
    }
    if (dump) dump->write(reinterpret_cast<const char*>(indices), 2 * count * sizeof(uint32_t));
    std::cout << label << " indices=" << count << " weights=" << count << " differences=0\n";
}

void synthetic(Context& gpu, const std::filesystem::path& shader, const Words& table) {
    for (uint32_t cols : {768u, 4096u}) {
        constexpr uint32_t rows = 4;
        const auto rowWords = cols / 4 * bitsPerPeriod / 32;
        Words codes(rows * rowWords);
        const Words scales{0x40003c00u, 0x80003400u}; // includes negative zero
        for (const auto& pattern : {"zeros", "ones", "alternating", "neighbors"}) {
            const std::string name(pattern);
            for (size_t i = 0; i < codes.size(); ++i) {
                const auto row = i / rowWords;
                if (name == "zeros") codes[i] = 0;
                if (name == "ones") codes[i] = UINT32_MAX;
                if (name == "alternating") codes[i] = i % 2 ? 0x55555555u : 0xaaaaaaaau;
                if (name == "neighbors") codes[i] = row % 2 ? UINT32_MAX : 0;
            }
            checkMatrix(gpu, shader, table, {codes, scales, rows, cols},
                        name + "/" + std::to_string(cols), nullptr);
        }
    }
}
}

int main(int argc, char** argv) {
    try {
        require(argc == 4 || argc == 5, "usage: codec GPU shader.spv layer-data-dir [new-audit-dir]");
        const std::filesystem::path dir(argv[3]);
        const auto bank = dir / bankName;
        testLayout(bank);
        const auto table = loadTable(dir / tableName);
        constexpr std::array ids{0u, 256u, 511u};
        std::array<Words, ids.size()> records;
        for (size_t i = 0; i < ids.size(); ++i)
            records[i] = rtr2::readRecord(bank, ids[i]);
        Context gpu(argv[1]);
        synthetic(gpu, argv[2], table);
        std::ofstream dump;
        if (argc == 5) {
            dump.exceptions(std::ios::badbit | std::ios::failbit);
            require(std::filesystem::create_directory(argv[4]), "audit directory must be new");
            dump.open(std::filesystem::path(argv[4]) / "results.bin", std::ios::binary);
        }
        for (size_t i = 0; i < ids.size(); ++i) {
            const auto record = rtr2::view(records[i]);
            const auto label = "expert/" + std::to_string(ids[i]);
            checkMatrix(gpu, argv[2], table, record.w1, label + "/W1", argc == 5 ? &dump : nullptr);
            checkMatrix(gpu, argv[2], table, record.w2, label + "/W2", argc == 5 ? &dump : nullptr);
        }
        if (dump.is_open()) dump.close();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "codec failed: " << e.what() << '\n';
        return 1;
    }
}
