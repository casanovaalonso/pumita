#include "quant/ffn_stream.hpp"

#include <bit>
#include <cstdint>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using quant_amd::stream_ffn;

void check(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

template<class E, class F>
void reject(F f) {
    try { f(); }
    catch (const E&) { return; }
    throw std::runtime_error("expected rejection");
}

std::string bytes(const std::vector<uint16_t>& data) {
    return {reinterpret_cast<const char*>(data.data()), data.size() * sizeof(uint16_t)};
}

void reference(size_t rows, size_t cols) {
    std::mt19937 rng(3921);
    std::vector<uint16_t> bf(rows * cols);
    std::vector<float> fp(rows * cols);
    for (size_t i = 0; i < bf.size(); ++i) {
        bf[i] = static_cast<uint16_t>((rng() & 0x8000u) | (0x3800u + rng() % 0xc00u));
        fp[i] = std::bit_cast<float>(static_cast<uint32_t>(bf[i]) << 16);
    }
    const auto* traits = ggml_get_type_traits(GGML_TYPE_Q4_0);
    if (!traits || !traits->from_float_ref || traits->blck_size != 32 || traits->type_size != 18)
        throw std::runtime_error("wrong Q4_0 ABI");
    std::vector<uint16_t> expected(fp.size() / 32 * 9);
    traits->from_float_ref(fp.data(), expected.data(), static_cast<int64_t>(fp.size()));
    std::istringstream input("x" + bytes(bf) + "trailer");
    input.seekg(1);
    std::ostringstream output;
    output << "prefix";
    const auto count = stream_ffn(input, output, rows, cols, GGML_TYPE_Q4_0);
    check(count == expected.size() * 2 && output.str() == "prefix" + bytes(expected), "ggml mismatch");
    check(input.get() == 't', "overread");
}

void known() {
    // The first of the tied extrema decides the sign of the scale. The
    // element at position i+16 occupies the high nibble, not position i+1.
    std::vector<uint16_t> bf(4096);
    bf[0] = 0x4100;  // +8 => scale -1
    bf[16] = 0xc100; // -8
    bf[1] = 0x3f00;  // +0.5
    bf[17] = 0xbf00; // -0.5
    bf[32] = 0xc100;
    bf[48] = 0x4100;
    bf[33] = 0x3f00;
    bf[49] = 0xbf00;
    bf[96] = 0xc8ff;  // +65280 scale, largest finite from a BF16 peak
    bf[128] = 0xb500; // +2^-24 scale, least positive FP16
    bf[160] = 0x3480; // -2^-25 rounds to -0 in storage, still codes the peak
    std::istringstream input(bytes(bf));
    std::ostringstream output;
    check(stream_ffn(input, output, 1, 4096, GGML_TYPE_Q4_0) == 2304, "wrong row size");
    const auto s = output.str();
    auto byte = [&](size_t i) { return static_cast<unsigned char>(s.at(i)); };
    check(byte(0) == 0 && byte(1) == 0xbc && byte(2) == 0xf0 && byte(3) == 0x98, "negative scale");
    check(byte(18) == 0 && byte(19) == 0x3c && byte(20) == 0xf0 && byte(21) == 0x89, "positive scale");
    check(byte(36) == 0 && byte(37) == 0x80 && byte(38) == 0x88, "zero block");
    check(byte(54) == 0xf8 && byte(55) == 0x7b, "largest finite scale");
    check(byte(72) == 1 && byte(73) == 0, "subnormal scale");
    check(byte(90) == 0 && byte(91) == 0x80 && byte(92) == 0x80, "rounded scale");
}

void invalid() {
    std::istringstream empty;
    std::ostringstream out;
    for (const auto type : {GGML_TYPE_TRELLIS2, GGML_TYPE_Q8_0, GGML_TYPE_Q4_1, GGML_TYPE_F32})
        reject<std::invalid_argument>([&] { stream_ffn(empty, out, 1, 4096, type); });
    for (uint64_t cols : {0ull, 32ull, 4095ull, 4097ull, UINT64_MAX})
        reject<std::invalid_argument>([&] { stream_ffn(empty, out, 1, cols, GGML_TYPE_Q4_0); });
    for (uint64_t rows : {0ull, 4097ull, UINT64_MAX})
        reject<std::invalid_argument>([&] { stream_ffn(empty, out, rows, 12288, GGML_TYPE_Q4_0); });
    check(empty.good() && out.str().empty(), "invalid setup touched streams");
    for (const auto bits : {0x7f80, 0xff80, 0xffc1, 0x7f7f, 0x4900, 0xc900, 0x0001}) {
        std::vector<uint16_t> bf(4096);
        bf.back() = static_cast<uint16_t>(bits);
        std::istringstream input(bytes(bf));
        reject<std::domain_error>([&] { stream_ffn(input, out, 1, 4096, GGML_TYPE_Q4_0); });
        check(out.str().empty(), "invalid row written");
    }
    std::istringstream short_input(std::string(16383, '\0'));
    reject<std::runtime_error>([&] { stream_ffn(short_input, out, 2, 4096, GGML_TYPE_Q4_0); });
    check(out.str().size() == 2304, "second row truncated");
    std::istringstream input(std::string(8192, '\0'));
    out.setstate(std::ios::badbit);
    reject<std::runtime_error>([&] { stream_ffn(input, out, 1, 4096, GGML_TYPE_Q4_0); });
}
}

int main() try {
    known();
    reference(3, 4096);
    reference(2, 12288);
    invalid();
    std::cout << "FFN Q4_0 reference, signed scales, errors and unsupported targets passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
