// One model per process, one fresh causal context window per document.
// Binary format (little endian): u32[4] {vocab, window, first, rows}, then
// int32[window] IDs and float32[rows][vocab] logits per document. Row i scores
// ids[first+i+1]. Directory mode writes one complete file per document.
#include "qwen3_backend.hpp"
#include "ggml-cpu.h"
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>
#define NOMINMAX
#include <windows.h>

namespace {
namespace fs = std::filesystem;
constexpr int window = 256, first = 128, rows = 127;
using Tokens = std::array<llama_token, window>;
static_assert(sizeof(llama_token) == 4 && sizeof(float) == 4 &&
              std::endian::native == std::endian::little && std::numeric_limits<float>::is_iec559);

int number(std::string_view s, int maximum) {
    int n = 0;
    const auto end = s.data() + s.size();
    const auto result = std::from_chars(s.data(), end, n);
    if (result.ec != std::errc{} || result.ptr != end || n < 0 || n > maximum)
        throw std::runtime_error("invalid numeric argument");
    return n;
}

Tokens tokenize(const llama_vocab * vocab, const std::string & text) {
    if (text.empty() || text.size() > 16 * 1024 * 1024 ||
        !MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), int(text.size()), nullptr, 0))
        throw std::runtime_error("expected a nonempty UTF-8 document up to 16 MiB");
    const auto bytes = int32_t(text.size());
    const int32_t n = llama_tokenize(vocab, text.data(), bytes, nullptr, 0, false, false);
    if (n == INT32_MIN || n > -window) throw std::runtime_error("need at least 256 tokens");
    std::vector<llama_token> all(-n);
    if (llama_tokenize(vocab, text.data(), bytes, all.data(), -n, false, false) != -n)
        throw std::runtime_error("inconsistent tokenizer");
    Tokens result{};
    std::copy_n(all.begin(), window, result.begin());
    return result;
}

std::vector<Tokens> inputs(const llama_vocab * vocab, const fs::path & source) {
    std::vector<Tokens> result;
    if (fs::is_directory(source)) {
        std::vector<fs::path> paths;
        for (const auto & item : fs::directory_iterator(source))
            if (item.is_regular_file() && item.path().extension() == ".txt") paths.push_back(item.path());
        std::sort(paths.begin(), paths.end());
        for (const auto & path : paths) {
            std::ifstream in(path, std::ios::binary);
            if (!in) throw std::runtime_error("cannot open document");
            std::ostringstream data;
            data << in.rdbuf();
            if (!data || in.bad()) throw std::runtime_error("cannot read document");
            std::cerr << "tokenizing " << path << '\n';
            result.push_back(tokenize(vocab, data.str()));
        }
    } else {
        std::ifstream in(source, std::ios::binary);
        for (std::string line; std::getline(in, line);) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (!line.empty()) result.push_back(tokenize(vocab, line));
        }
        if (!in.eof() || in.bad()) throw std::runtime_error("cannot read input");
    }
    if (result.empty()) throw std::runtime_error("no documents");
    return result;
}

struct Output {
    fs::path name, temp;
    HANDLE handle;
    explicit Output(const fs::path & path) : name(path), temp(path.wstring() + L".partial") {
        if (fs::exists(name)) throw std::runtime_error("refusing to overwrite output");
        handle = CreateFileW(temp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (handle == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot create temporary output");
    }
    Output(const Output &) = delete;
    Output & operator=(const Output &) = delete;
    ~Output() {
        if (handle != INVALID_HANDLE_VALUE) CloseHandle(handle);
        if (!temp.empty()) DeleteFileW(temp.c_str());
    }
    void write(const void * data, size_t bytes) {
        DWORD written = 0;
        if (bytes > MAXDWORD || !WriteFile(handle, data, DWORD(bytes), &written, nullptr) || written != bytes)
            throw std::runtime_error("output write failed");
    }
    void finish() {
        if (!CloseHandle(handle)) throw std::runtime_error("output close failed");
        handle = INVALID_HANDLE_VALUE;
        fs::rename(temp, name);
        temp.clear();
    }
};

void decode(llama_context * ctx, const Tokens & ids, int32_t vocab, Output & out) {
    auto memory = llama_get_memory(ctx);
    if (!memory) throw std::runtime_error("no context memory");
    llama_memory_clear(memory, true);
    if (llama_memory_seq_pos_max(memory, 0) >= 0) throw std::runtime_error("cache reset failed");
    llama_batch_ext_ptr batch(llama_batch_ext_init(ctx));
    if (!batch) throw std::runtime_error("cannot create batch");
    for (llama_pos pos = 0; pos < window; ++pos) {
        const auto i = llama_batch_ext_add_token(batch.get(), 0, ids[pos]);
        if (i != pos || !llama_batch_ext_set_pos(batch.get(), i, &pos) ||
            !llama_batch_ext_set_output_logits(batch.get(), i, pos >= first && pos < first + rows))
            throw std::runtime_error("cannot prepare evaluation batch");
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0)
        throw std::runtime_error("decode failed");
    for (int i = first; i < first + rows; ++i) {
        const float * values = llama_get_logits_ith(ctx, i);
        if (!values || !std::all_of(values, values + vocab, [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("invalid logits");
        out.write(values, sizeof(float) * vocab);
    }
}
} // namespace

int main(int argc, char ** argv) try {
    const bool tokens_only = argc == 5 && std::string_view(argv[4]) == "--tokens";
    if (argc < 4 || argc > 9)
        throw std::runtime_error("usage: moe_logits MODEL INPUT OUTPUT [--tokens | GPU_LAYERS UBATCH CPU_MOE MAX_PENDING CACHE_MIB]");
    const int layers = tokens_only ? 0 : argc > 4 ? number(argv[4], 1000) : 99;
    const int ubatch = argc > 5 ? number(argv[5], window) : 8;
    const bool cpu_moe = argc > 6 ? number(argv[6], 1) != 0 : true;
    const size_t pending = argc > 7 ? number(argv[7], INT32_MAX) : 0;
    const size_t cache = argc > 8 ? number(argv[8], 65536) : 2048;
    const fs::path output(argv[3]);
    const bool directory = fs::is_directory(output);
    if (ubatch < 1 || (!directory && (pending || fs::exists(output))))
        throw std::runtime_error("invalid microbatch, output path or queue limit");
    Backend backend;
    ggml_backend_dev_t devices[] = {layers ? select_vulkan("Vulkan0", false) : nullptr, nullptr};
    if (layers && !devices[0]) throw std::runtime_error("missing Vulkan0");
    // Same override as llama.cpp common.h's llm_ffn_exps_cpu_override().
    llama_model_tensor_buft_override overrides[] = {
        {R"(\.ffn_(up|down|gate|gate_up)_(ch|)exps)", ggml_backend_cpu_buffer_type()}, {nullptr, nullptr}};
    auto mp = llama_model_default_params();
    mp.devices = devices;
    mp.n_gpu_layers = layers;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.vocab_only = tokens_only;
    if (cpu_moe && layers) mp.tensor_buft_overrides = overrides;
    llama_model_ptr model(llama_model_load_from_file(argv[1], mp));
    if (!model) throw std::runtime_error("cannot load model");
    auto vocab = llama_model_get_vocab(model.get());
    const int32_t size = llama_vocab_n_tokens(vocab);
    if (size <= 0) throw std::runtime_error("invalid vocabulary size");
    const auto docs = inputs(vocab, argv[2]);
    llama_context_ptr ctx;
    if (!tokens_only) {
        auto cp = llama_context_default_params();
        cp.n_ctx = cp.n_batch = window;
        cp.n_ubatch = ubatch;
        cp.n_threads = cp.n_threads_batch = 6;
        cp.attention_type = LLAMA_ATTENTION_TYPE_CAUSAL;
        cp.type_k = cp.type_v = GGML_TYPE_F16;
        cp.moe_cache_size = cpu_moe && layers ? cache << 20 : 0;
        cp.moe_cache_cpu_share = 0;
        ctx.reset(llama_init_from_model(model.get(), cp));
        if (!ctx) throw std::runtime_error("cannot create context");
    }
    const auto path = [&](size_t i) {
        std::ostringstream file;
        file << std::setfill('0') << std::setw(6) << i << ".bin";
        return output / file.str();
    };
    std::unique_ptr<Output> out;
    const uint32_t header[] = {uint32_t(size), window, first, rows};
    for (size_t i = 0; i < docs.size(); ++i) {
        if (directory && i) {
            while (fs::exists(output / "hold") || (pending && i >= pending && fs::exists(path(i - pending))))
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        if (!out) {
            out = std::make_unique<Output>(directory ? path(i) : output);
            out->write(header, sizeof(header));
        }
        out->write(docs[i].data(), sizeof(Tokens));
        if (!tokens_only) decode(ctx.get(), docs[i], size, *out);
        if (directory || i + 1 == docs.size()) {
            out->finish();
            out.reset();
        }
        std::cerr << "document " << i + 1 << '/' << docs.size() << " vocab " << size << '\n';
    }
    return 0;
} catch (const std::exception & e) {
    std::cerr << "moe_logits: " << e.what() << '\n';
    return 1;
}
