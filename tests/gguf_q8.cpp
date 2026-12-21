#include "quant/q8_stream.hpp"
#include <ggml.h>

#include <bit>
#include <cstdint>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using quant_amd::stream_q8_0;

namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class Exception, class F>
void rejects(F fn) {
    try { fn(); }
    catch (const Exception&) { return; }
    throw std::runtime_error("missing rejection");
}

std::string bytes(const std::vector<uint16_t>& data) {
    return {reinterpret_cast<const char*>(data.data()), data.size() * sizeof(uint16_t)};
}

void compare(int rows, int cols) {
    std::mt19937 rng(20261221);
    const int n = rows * cols;
    std::vector<uint16_t> bf(n);
    std::vector<float> fp(n);
    for (int i = 0; i < n; ++i) {
        bf[i] = static_cast<uint16_t>((rng() & 0x8000u) | (0x3000u + rng() % 0x1400u));
        fp[i] = std::bit_cast<float>(static_cast<uint32_t>(bf[i]) << 16);
    }
    const auto* traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
    if (!traits || traits->blck_size != 32 || traits->type_size != 34 || !traits->from_float_ref) {
        throw std::runtime_error("incompatible ggml Q8_0 traits");
    }
    std::vector<uint16_t> expected(n / 32 * 17);
    traits->from_float_ref(fp.data(), expected.data(), n);
    std::istringstream input("x" + bytes(bf) + "trailer");
    input.seekg(1);
    std::ostringstream output;
    output << "prefix";
    const auto count = stream_q8_0(input, output, rows, cols);
    require(count == expected.size() * 2 && output.str() == "prefix" + bytes(expected),
            "different bytes from pinned ggml");
    require(input.get() == 't', "overread into following tensor");
}

void rounding() {
    // BF16 127 sets d=1. The next values are +/-0.5 and +/-1.5.
    std::vector<uint16_t> bf(96);
    bf[0] = 0x42fe;
    bf[1] = 0x3f00;
    bf[2] = 0xbf00;
    bf[3] = 0x3fc0;
    bf[4] = 0xbfc0;
    bf[5] = 0x8000;
    bf[64] = 0x0080 + 0x1000; // Tiny scale rounds to FP16 zero.
    std::istringstream input(bytes(bf));
    std::ostringstream output;
    require(stream_q8_0(input, output, 3, 32) == 102, "wrong block size");
    std::string expected(102, '\0');
    expected[1] = 0x3c;
    expected[2] = 127;
    expected[3] = 1;
    expected[4] = -1;
    expected[5] = 2;
    expected[6] = -2;
    expected[70] = 127;
    require(output.str() == expected, "ties, signed zero or scale underflow");
}

void invalid() {
    std::istringstream empty;
    std::ostringstream out;
    for (uint64_t cols : {0ull, 31ull, 33ull, UINT64_MAX - 31ull}) {
        rejects<std::invalid_argument>([&] { stream_q8_0(empty, out, 1, cols); });
    }
    rejects<std::invalid_argument>([&] { stream_q8_0(empty, out, 0, 32); });
    rejects<std::invalid_argument>([&] { stream_q8_0(empty, out, UINT64_MAX, 32); });
    require(empty.good() && out.str().empty(), "invalid shape touched streams");
    for (auto bad : {0x7f80, 0xff80, 0x7fc1, 0x7f7f, 0x0001}) {
        std::vector<uint16_t> bf(32);
        bf[31] = static_cast<uint16_t>(bad);
        std::istringstream input(bytes(bf));
        rejects<std::domain_error>([&] { stream_q8_0(input, out, 1, 32); });
        require(out.str().empty(), "invalid block written");
    }
    std::istringstream truncated(std::string(127, '\0'));
    rejects<std::runtime_error>([&] { stream_q8_0(truncated, out, 2, 32); });
    require(out.str().size() == 34, "truncated second row");
    std::istringstream input(std::string(64, '\0'));
    out.setstate(std::ios::badbit);
    rejects<std::runtime_error>([&] { stream_q8_0(input, out, 1, 32); });
}
}

int main() try {
    rounding();
    compare(3, 32);
    compare(7, 4096);
    compare(3, 12288);
    compare(2, 12320);
    invalid();
    std::cout << "gguf_q8 passed: exact reference bytes, rounding, ranges and I/O\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
