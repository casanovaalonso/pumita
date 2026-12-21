// QG01 tasks for the pinned Qwen3-8B reader. All binary values are little endian.
#include "qwen3_backend.hpp"
#include <bit>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <regex>
#include <span>
#include <vector>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

namespace {
constexpr int vocab_size = 151936;
constexpr int max_context = 40960;
constexpr int max_new = 512;
constexpr int batch_size = 512;
static_assert(std::endian::native == std::endian::little && sizeof(llama_token) == 4);
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

struct Prompt {
    int32_t kind; // 0: score ABCD, 1: generate through EOS or the token limit
    std::vector<llama_token> ids;
    std::string text;
};

struct Request {
    int32_t count;
    llama_token eos;
    std::array<llama_token, 4> options;
    std::vector<Prompt> prompts;
    int32_t context = 0;
};

int fail(int code, const char * message) {
    std::cerr << "qwen3_generate: " << message << '\n';
    return code;
}

bool read_bytes(std::istream & in, void * data, size_t bytes) {
    return bool(in.read(static_cast<char *>(data), static_cast<std::streamsize>(bytes)));
}

int read_request(const char * path, Request & req) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    const std::streamoff length = in.tellg();
    char magic[4];
    if (!in.seekg(0) || !read_bytes(in, magic, 4) || std::string_view(magic, 4) != "QG01" ||
        !read_bytes(in, &req.count, 4) || req.count <= 0 ||
        !read_bytes(in, &req.eos, 4) || req.eos < 0 || req.eos >= vocab_size ||
        !read_bytes(in, req.options.data(), 16)) return fail(2, "invalid header");
    for (auto id : req.options) {
        if (id < 0 || id >= vocab_size || id == req.eos ||
            std::count(req.options.begin(), req.options.end(), id) != 1) return fail(2, "invalid header options");
    }

    // Validate every record before Vulkan initialization. Never allocate from an
    // unchecked count or silently truncate a prompt to fit the context.
    for (int i = 0; i < req.count; ++i) {
        int32_t fields[3];
        if (!read_bytes(in, fields, sizeof fields)) return fail(2, "missing record");
        const auto [kind, n, bytes] = fields;
        if ((kind != 0 && kind != 1) || n <= 0 || bytes <= 0) return fail(2, "invalid record");
        const int reserve = kind == 1 ? max_new : 0;
        if (n > max_context - reserve) return fail(2, "insufficient context");
        req.context = std::max(req.context, (n + reserve + 255) / 256 * 256);
        const std::streamoff available = length - static_cast<std::streamoff>(in.tellg());
        if (available < int64_t(n) * 4 + bytes) return fail(2, "incomplete record");
        Prompt prompt{kind, std::vector<llama_token>(n), std::string(bytes, '\0')};
        if (!read_bytes(in, prompt.ids.data(), n * sizeof(llama_token)) ||
            !read_bytes(in, prompt.text.data(), bytes)) return fail(2, "cannot read record");
        const auto [lo, hi] = std::minmax_element(prompt.ids.begin(), prompt.ids.end());
        if (*lo < 0) return fail(2, "negative token");
        if (*hi >= vocab_size) return fail(2, "token outside vocabulary");
        if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, prompt.text.data(), bytes, nullptr, 0)) {
            return fail(2, "invalid UTF-8 prompt");
        }
        req.prompts.push_back(std::move(prompt));
    }
    if (in.peek() != EOF || in.bad()) return fail(2, "trailing bytes or input error");
    return 0;
}

bool verify_tokens(const llama_vocab * vocab, const Request & req) {
    if (!vocab || llama_vocab_n_tokens(vocab) != vocab_size || llama_vocab_eos(vocab) != req.eos) return false;
    for (int i = 0; i < 4; ++i) {
        const char option[2] = {' ', char('A' + i)};
        llama_token id;
        if (llama_tokenize(vocab, option, 2, &id, 1, false, false) != 1 || id != req.options[i]) return false;
    }
    for (const auto & prompt : req.prompts) {
        const int32_t n = static_cast<int32_t>(prompt.ids.size());
        std::vector<llama_token> ids(n);
        if (llama_tokenize(vocab, prompt.text.data(), static_cast<int32_t>(prompt.text.size()),
                           ids.data(), n, false, false) != n || ids != prompt.ids) return false;
    }
    return true;
}

// Positions are absolute within the document, even across physical batches.
const float * decode(llama_context * ctx, llama_batch_ext * batch,
                     std::span<const llama_token> tokens, llama_pos start) {
    while (!tokens.empty()) {
        llama_batch_ext_clear(batch);
        const auto chunk = tokens.first(std::min<size_t>(tokens.size(), llama_n_batch(ctx)));
        for (size_t j = 0; j < chunk.size(); ++j) {
            const auto idx = llama_batch_ext_add_token(batch, 0, chunk[j]);
            if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &start) ||
                !llama_batch_ext_set_output_logits(batch, idx, j + 1 == chunk.size())) return nullptr;
            ++start;
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) return nullptr;
        tokens = tokens.subspan(chunk.size());
    }
    const float * logits = llama_get_logits_ith(ctx, -1);
    if (!logits || !std::all_of(logits, logits + vocab_size, [](float x) { return std::isfinite(x); })) {
        return nullptr;
    }
    return logits;
}

bool write_bytes(HANDLE out, const void * data, size_t bytes) {
    DWORD written = 0;
    return bytes <= MAXDWORD && WriteFile(out, data, static_cast<DWORD>(bytes), &written, nullptr)
           && written == bytes;
}

int run_tasks(llama_context * ctx, const Request & req, HANDLE out) {
    llama_batch_ext_ptr batch(llama_batch_ext_init(ctx));
    auto memory = llama_get_memory(ctx);
    if (!batch || !memory || !llama_n_batch(ctx)) return fail(6, "missing batch or KV cache");
    if (!write_bytes(out, "QO01", 4) || !write_bytes(out, &req.count, 4) ||
        !write_bytes(out, &req.context, 4)) return fail(8, "cannot write header");
    for (int i = 0; i < req.count; ++i) {
        const auto & prompt = req.prompts[i];
        llama_memory_clear(memory, true);
        const auto kv_max = llama_memory_seq_pos_max(memory, 0);
        if (kv_max != -1 || llama_memory_seq_pos_min(memory, 0) != -1) return fail(7, "residual KV");
        const float * logits = decode(ctx, batch.get(), prompt.ids, 0);
        const auto n = static_cast<int32_t>(prompt.ids.size());
        if (!logits || llama_memory_seq_pos_max(memory, 0) != n - 1 ||
            llama_memory_seq_pos_min(memory, 0) != 0) return fail(7, "incomplete prompt decode");

        float scores[4]{};
        llama_token generated[max_new]{};
        int32_t count = 0;
        int32_t reason = 0;
        if (prompt.kind == 0) {
            for (int j = 0; j < 4; ++j) scores[j] = logits[req.options[j]];
        } else {
            // std::max_element chooses the lowest ID on exact ties. Keep EOS in
            // the trace and check it before classifying a 512th token as truncated.
            for (;;) {
                const auto next = static_cast<llama_token>(std::max_element(logits, logits + vocab_size) - logits);
                generated[count++] = next;
                if (next == req.eos) { reason = 1; break; }
                if (count == max_new) { reason = 2; break; }
                logits = decode(ctx, batch.get(), {&next, 1}, n + count - 1);
                if (!logits) return fail(7, "generation failed");
            }
        }
        // Echo the exact IDs passed to the reader. The caller knows the record
        // length and checks the echo against the corresponding manifest row.
        const int32_t result[] = {i, prompt.kind, kv_max, reason, count};
        if (!write_bytes(out, result, sizeof result) ||
            !write_bytes(out, prompt.ids.data(), prompt.ids.size() * sizeof(llama_token)) ||
            !(prompt.kind == 0 ? write_bytes(out, scores, sizeof scores)
                               : write_bytes(out, generated, count * sizeof(llama_token)))) {
            return fail(8, "cannot write task result");
        }
    }
    return 0;
}
} // namespace

int main(int argc, char ** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--devices") {
        Backend backend;
        select_vulkan({}, true);
        return std::cout ? 0 : 1;
    }
    constexpr auto usage = "usage: qwen3_generate --devices | MODEL GPU_LAYERS VulkanN EXPECTED_ID INPUT.bin OUTPUT.bin";
    if (argc != 7) return fail(1, usage);
    int gpu_layers;
    const std::string_view layers(argv[2]);
    const auto end = layers.data() + layers.size();
    const auto parsed = std::from_chars(layers.data(), end, gpu_layers);
    if (parsed.ec != std::errc{} || parsed.ptr != end || gpu_layers < -1 ||
        !std::regex_match(argv[3], std::regex("Vulkan[0-9]+")) ||
        !std::regex_match(argv[4], std::regex("luid:[0-9a-f]{16}|pci:[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}[.][0-7]")) ||
        !*argv[1] || !*argv[5] || !*argv[6]) return fail(1, usage);

    Request req{};
    if (int status = read_request(argv[5], req)) return status;
    std::error_code ec;
    if (std::filesystem::exists(argv[6], ec) || ec) return fail(2, "output exists or is inaccessible");

    Backend backend;
    ggml_backend_dev_t devices[] = {select_vulkan(argv[3], false, argv[4]), nullptr};
    if (!devices[0]) return fail(3, "no matching Vulkan device and physical ID");
    auto mp = llama_model_default_params();
    mp.devices = devices;
    mp.n_gpu_layers = gpu_layers;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    llama_model_ptr model(llama_model_load_from_file(argv[1], mp));
    if (!model) return fail(4, "cannot load GGUF");
    if (req.context > llama_model_n_ctx_train(model.get())) return fail(5, "context exceeds model limit");
    if (!verify_tokens(llama_model_get_vocab(model.get()), req)) return fail(5, "GGUF/HF token mismatch");

    auto cp = llama_context_default_params();
    cp.n_ctx = req.context;
    cp.n_batch = cp.n_ubatch = std::min(req.context, batch_size);
    cp.n_threads = cp.n_threads_batch = 6;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    if (!ctx || llama_n_ctx(ctx.get()) != cp.n_ctx) return fail(6, "unexpected context capacity");
    std::cerr << "qwen3_generate device=" << argv[3] << " id=" << argv[4]
              << " requested_gpu_layers=" << gpu_layers << " n_ctx=" << llama_n_ctx(ctx.get())
              << " n_vocab=" << vocab_size << " eos_id=" << req.eos << " option_ids="
              << req.options[0] << ',' << req.options[1] << ',' << req.options[2] << ',' << req.options[3] << '\n'
              << "qwen3_runtime n_batch=" << llama_n_batch(ctx.get()) << " n_ubatch=" << llama_n_ubatch(ctx.get())
              << " n_threads=" << llama_n_threads(ctx.get()) << " n_threads_batch=" << llama_n_threads_batch(ctx.get())
              << " type_k=" << ggml_type_name(cp.type_k) << " type_v=" << ggml_type_name(cp.type_v) << '\n';
    if (!std::cerr) return fail(8, "cannot write run metadata");
    HANDLE out = CreateFileA(argv[6], GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (out == INVALID_HANDLE_VALUE) return fail(8, "cannot create new output");
    const int status = run_tasks(ctx.get(), req, out);
    if (!CloseHandle(out)) return fail(8, "cannot close output");
    return status;
}
