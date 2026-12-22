// ARC-Challenge zero-shot continuation scorer. Input is produced by evaluation/moe_arc.py.
#include "qwen3_backend.hpp"
#include "ggml-cpu.h"
#include <bit>
#include <charconv>
#include <cmath>
#include <fstream>
#include <span>
#include <stdexcept>
#include <vector>

namespace {
static_assert(std::endian::native == std::endian::little);
using Tokens = std::vector<llama_token>;

uint32_t read_count(std::istream & in, uint32_t limit) {
    uint32_t n;
    if (!in.read(reinterpret_cast<char *>(&n), sizeof n) || n == 0 || n > limit)
        throw std::runtime_error("invalid count");
    return n;
}

std::string read_text(std::istream & in) {
    std::string s(read_count(in, 8192), '\0');
    if (!in.read(s.data(), s.size())) throw std::runtime_error("short input");
    return s;
}

Tokens encode(const llama_vocab * vocab, const std::string & text) {
    Tokens ids(512);
    int n = llama_tokenize(vocab, text.data(), int(text.size()), ids.data(), int(ids.size()), false, false);
    if (n <= 0) throw std::runtime_error("empty or oversized input");
    ids.resize(n);
    return ids;
}

void decode(llama_context * ctx, int seq, int start, std::span<const llama_token> ids, int outputs_from) {
    llama_batch_ext_ptr batch(llama_batch_ext_init(ctx));
    if (!batch) throw std::runtime_error("batch allocation failed");
    for (int i = 0; i < int(ids.size()); ++i) {
        llama_pos pos = start + i;
        if (llama_batch_ext_add_token(batch.get(), seq, ids[i]) != i ||
            !llama_batch_ext_set_pos(batch.get(), i, &pos) ||
            !llama_batch_ext_set_output_logits(batch.get(), i, i >= outputs_from))
            throw std::runtime_error("invalid token batch");
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0)
        throw std::runtime_error("decode failed");
}

double logprob(const float * logits, int size, llama_token target) {
    if (!logits || target < 0 || target >= size) throw std::runtime_error("invalid logits or target");
    double peak = *std::max_element(logits, logits + size);
    double sum = 0;
    for (int i = 0; i < size; ++i) sum += std::exp(logits[i] - peak);
    double lp = (logits[target] - peak) - std::log(sum);
    if (!std::isfinite(lp)) throw std::runtime_error("nonfinite log probability");
    return lp;
}
}

int main(int argc, char ** argv) try {
    if (argc != 6) throw std::runtime_error("usage: moe_arc MODEL INPUT OUTPUT GPU_LAYERS shared|direct|tokens");
    const std::string_view mode(argv[5]);
    const bool shared = mode == "shared", tokens = mode == "tokens";
    if (!shared && !tokens && mode != "direct") throw std::runtime_error("invalid mode");
    int layers;
    auto end = argv[4] + std::string_view(argv[4]).size();
    auto parsed = std::from_chars(argv[4], end, layers);
    if (parsed.ec != std::errc{} || parsed.ptr != end || layers < 0 || layers > 999)
        throw std::runtime_error("invalid GPU layer count");
    std::ifstream in(argv[2], std::ios::binary);
    auto count = read_count(in, 1172);
    std::ofstream out(argv[3]);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out << std::setprecision(17);
    if (tokens && layers != 0) throw std::runtime_error("tokens mode requires zero GPU layers");
    Backend backend;
    ggml_backend_dev_t devices[] = {layers ? select_vulkan("Vulkan0", false) : nullptr, nullptr};
    if (layers && !devices[0]) throw std::runtime_error("missing Vulkan0");
    llama_model_tensor_buft_override overrides[] = {
        {R"(\.ffn_(up|down|gate|gate_up)_(ch|)exps)", ggml_backend_cpu_buffer_type()}, {nullptr, nullptr}};
    auto mp = llama_model_default_params();
    mp.devices = devices;
    mp.n_gpu_layers = layers;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.vocab_only = tokens;
    if (layers) mp.tensor_buft_overrides = overrides;
    llama_model_ptr model(llama_model_load_from_file(argv[1], mp));
    if (!model) throw std::runtime_error("cannot load model");
    auto vocab = llama_model_get_vocab(model.get());
    const int size = llama_vocab_n_tokens(vocab);
    if (size <= 0) throw std::runtime_error("invalid vocabulary");
    auto cp = llama_context_default_params();
    cp.n_ctx = 1024;
    cp.n_seq_max = 2;
    cp.kv_unified = true;
    cp.n_batch = 512;
    cp.n_ubatch = 128;
    cp.n_threads = cp.n_threads_batch = 6;
    cp.attention_type = LLAMA_ATTENTION_TYPE_CAUSAL;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    cp.moe_cache_size = layers ? (size_t(2048) << 20) : 0;
    cp.moe_cache_cpu_share = 0;
    llama_context_ptr ctx;
    llama_memory_t mem = nullptr;
    if (!tokens) {
        ctx.reset(llama_init_from_model(model.get(), cp));
        if (!ctx) throw std::runtime_error("cannot create context");
        mem = llama_get_memory(ctx.get());
        if (!mem) throw std::runtime_error("no context memory");
    }
    for (uint32_t q = 0; q < count; ++q) {
        const auto text = read_text(in);
        const auto prompt = encode(vocab, text);
        int n = int(prompt.size());
        std::vector<float> first;
        if (shared) {
            llama_memory_clear(mem, true);
            decode(ctx.get(), 0, 0, prompt, n - 1);
            auto logits = llama_get_logits_ith(ctx.get(), n - 1);
            if (!logits) throw std::runtime_error("missing prompt logits");
            // Later decodes invalidate the prompt logits. Keep sequence 0 at the prompt boundary.
            first.assign(logits, logits + size);
        }
        auto choices = read_count(in, 5);
        for (uint32_t j = 0; j < choices; ++j) {
            const auto full = encode(vocab, text + read_text(in));
            if (int(full.size()) <= n || !std::equal(prompt.begin(), prompt.end(), full.begin()))
                throw std::runtime_error("tokenization changed at prompt boundary");
            double score = 0;
            if (mode == "direct") {
                llama_memory_clear(mem, true);
                decode(ctx.get(), 0, 0, std::span(full).first(full.size() - 1), n - 1);
                for (int k = n; k < int(full.size()); ++k)
                    score += logprob(llama_get_logits_ith(ctx.get(), k - 1), size, full[k]);
            }
            if (shared) score = logprob(first.data(), size, full[n]);
            if (shared && int(full.size()) > n + 1) {
                if (!llama_memory_seq_rm(mem, 1, -1, -1) || llama_memory_seq_pos_max(mem, 0) != n - 1)
                    throw std::runtime_error("prompt cache invalid");
                llama_memory_seq_cp(mem, 0, 1, -1, -1);
                if (llama_memory_seq_pos_max(mem, 1) != n - 1) throw std::runtime_error("copy failed");
                decode(ctx.get(), 1, n, std::span(full).subspan(n, full.size() - n - 1), 0);
                for (int k = n + 1; k < int(full.size()); ++k)
                    score += logprob(llama_get_logits_ith(ctx.get(), k - n - 1), size, full[k]);
            }
            out << q << ' ' << j << ' ' << score << ' ' << n;
            for (auto id : full) out << ' ' << id;
            out << '\n';
        }
        out.flush();
        std::cerr << "question " << q + 1 << '/' << count << '\n';
    }
    if (in.peek() != EOF || in.bad()) throw std::runtime_error("invalid input trailer");
    out.close();
    return 0;
} catch (const std::exception & e) {
    std::cerr << "moe_arc: " << e.what() << '\n';
    return 1;
}
