#include "expert.hpp"
#include <bit>
#include <charconv>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string_view>

namespace {
using namespace moe;
uint32_t number(std::string_view text) {
    uint32_t v;
    auto end = text.data() + text.size();
    auto parsed = std::from_chars(text.data(), end, v);
    if (parsed.ec != std::errc{} || parsed.ptr != end)
        throw std::invalid_argument("Invalid unsigned argument");
    return v;
}

Words read(const Path& path, uint32_t size) {
    if (size > 4096) throw std::invalid_argument("Input too large");
    Words input(size);
    std::ifstream in(path, std::ios::binary);
    if (!in.read(reinterpret_cast<char*>(input.data()), 4*size) || in.peek() != EOF)
        throw std::runtime_error("Input size mismatch: " + path.string());
    return input;
}

void save(const Path& path, const Words& data) {
    if (std::filesystem::exists(path)) throw std::runtime_error("Output already exists");
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(data.data()), data.size()*4);
    out.close();
}
}

int main(int argc, char** argv) {
    try {
        if (argc < 8) throw std::invalid_argument("t4 GPU BUILD REF operation arguments...");
        const Path shaders(argv[2]), factors = Path(argv[3]) / "rotations";
        const std::string_view op(argv[4]), mode(argv[5]);
        Context gpu(argv[1]);
        if (op == "rotate" && argc == 9) {
            save(argv[8], rotate(gpu, shaders, factors, number(argv[6]), read(argv[7], number(mode))));
            return 0;
        }
        if (mode != "fp32" && mode != "bf16") throw std::invalid_argument("Unknown precision");
        if (op == "activate" && argc == 8) {
            save(argv[7], activate(gpu, shaders, read(argv[6], 4096), mode == "bf16"));
            return 0;
        }
        if (op != "expert" || argc != 19) throw std::invalid_argument("Expected ten experts");
        ExpertIds ids;
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = number(argv[9+i]);
        auto stages = runExperts(gpu, shaders, factors, argv[6], ids, read(argv[7], 768), mode == "bf16");
        Words output;
        for (size_t i = 0; i < ids.size(); ++i) {
            for (const auto* stage : {&stages.w1, &stages.activation, &stages.w2}) {
                const auto n = stage->size() / ids.size();
                output.insert(output.end(), stage->begin() + i*n, stage->begin() + (i+1)*n);
            }
        }
        save(argv[8], output);
    } catch (const std::exception& e) {
        std::cerr << "T4: " << e.what() << '\n';
        return 1;
    }
}
