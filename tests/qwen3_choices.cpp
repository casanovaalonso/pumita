// Score the next-token logits of four choices using our llama.cpp build.
#include "qwen3_backend.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string_view>

int check_matmul(ggml_backend_dev_t device);

namespace {
constexpr int batch_size = 512;

bool process_question(llama_context * ctx, llama_batch_ext * batch, std::istream & in,
                      int count, int vocab_size) {
    llama_memory_clear(llama_get_memory(ctx), false);
    for (int first = 0; first < count; first += batch_size) {
        llama_batch_ext_clear(batch);
        const int end = std::min(count, first + batch_size);
        for (llama_pos pos = first; pos < end; ++pos) {
            llama_token token;
            if (!(in >> token) || token < 0 || token >= vocab_size) return false;
            const auto idx = llama_batch_ext_add_token(batch, 0, token);
            if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &pos) ||
                !llama_batch_ext_set_output_logits(batch, idx, pos == end - 1)) return false;
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) return false;
    }
    return true;
}
} // namespace

int main(int argc, char ** argv) {
    if (argc == 4 && std::string_view(argv[1]) == "--check-matmul" && *argv[2] && *argv[3]) {
        Backend backend;
        auto device = select_vulkan(argv[2], false, argv[3]);
        if (!device) return 3;
        return check_matmul(device);
    }
    if (argc == 2 && std::string_view(argv[1]) == "--devices") {
        Backend backend;
        select_vulkan({}, true);
        return std::cout ? 0 : 1;
    }
    if (argc != 5 && !(argc == 7 && std::string_view(argv[5]) == "--device" && *argv[6])) {
        std::cerr << "usage: qwen3_choices --devices | --check-matmul VulkanN ID | "
                     "MODEL GPU_LAYERS TOKEN_FILE OUTPUT [--device VulkanN]\n";
        return 1;
    }
    int gpu_layers;
    const std::string_view layers(argv[2]);
    const auto parsed = std::from_chars(layers.data(), layers.data()+layers.size(), gpu_layers);
    if (parsed.ec != std::errc{} || parsed.ptr != layers.data()+layers.size() || gpu_layers < -1) return 1;
    std::ifstream in(argv[3]);
    int rows, longest;
    std::array<llama_token,4> choices{};
    if (!(in >> rows >> longest) || rows < 1 || longest < 1 || longest > 40960) return 2;
    Backend backend;
    ggml_backend_dev_t devices[] = {select_vulkan(argc == 7 ? argv[6] : "", false), nullptr};
    if (!devices[0]) {
        std::cerr << "No unique Vulkan device. Use --devices and --device VulkanN.\n";
        return 3;
    }
    auto mp = llama_model_default_params();
    mp.devices = devices;
    mp.n_gpu_layers = gpu_layers;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    llama_model_ptr model(llama_model_load_from_file(argv[1], mp));
    if (!model) return 4;
    const auto * vocab = llama_model_get_vocab(model.get());
    const auto size = llama_vocab_n_tokens(vocab);
    for (int j = 0; j < 4; ++j) {
        char text[] = {' ', char('A'+j)};
        llama_token token;
        if (!(in >> choices[j]) || llama_tokenize(vocab,text,2,&token,1,false,false) != 1
                || token != choices[j]) return 5;
    }
    auto cp = llama_context_default_params();
    cp.n_ctx = (longest+255)/256*256;
    cp.n_batch = cp.n_ubatch = batch_size;
    cp.n_threads = cp.n_threads_batch = 6;
    llama_context_ptr ctx(llama_init_from_model(model.get(),cp));
    if (!ctx) return 6;
    llama_batch_ext_ptr batch(llama_batch_ext_init(ctx.get()));
    if (!batch) return 6;
    std::ofstream out(argv[4]);
    if (!out) return 2;
    out << std::setprecision(9);
    for (int r = 0; r < rows; ++r) {
        int index, n;
        if (!(in >> index >> n) || n < 1 || n > longest) return 7;
        if (!process_question(ctx.get(), batch.get(), in, n, size)) {
            std::cerr << "Failed question " << index << '\n';
            return 9;
        }
        const float * logits = llama_get_logits_ith(ctx.get(),-1);
        if (!logits) return 10;
        out << index;
        for (int c : choices) {
            if (!std::isfinite(logits[c])) return 11;
            out << ' ' << logits[c];
        }
        out << std::endl;
        if (!out) return 12;
    }
    return 0;
}
