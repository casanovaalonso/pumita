#include "vk_context.hpp"
#include <iostream>
#include <string_view>

int benchMain(int argc, char** argv);
int main(int argc, char** argv) {
    if (argc > 3) return benchMain(argc, argv);
    if (argc != 3 || std::string_view(argv[1]) != "--device") {
        std::cerr << "Usage: moe_bench --device <exact discrete GPU name>\n";
        return 64;
    }
    try {
        Context gpu(argv[2]);
        std::vector<uint32_t> words(4099);
        for (uint32_t i = 0; i < words.size(); ++i) words[i] = 0x12345678u + i;
        gpu.upload(words);
        if (gpu.readback() != words) throw std::runtime_error("Copy mismatch");
        double ns = gpu.dispatch(MOE_SHADER);
        for (uint32_t i = 0; i < words.size(); ++i) words[i] = (words[i] ^ 0xa5a5a5a5u) + i;
        if (gpu.readback() != words) throw std::runtime_error("Compute mismatch");
        std::cout << "verified_words=" << words.size() << " gpu_ns=" << ns << '\n';
    } catch (const DeviceNotFound& e) {
        std::cerr << e.what() << '\n';
        return 2;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
