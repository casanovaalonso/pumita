// One model per process, one fresh KV cache per 256-token document.
#include "qwen3_backend.hpp"
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <regex>
#include <sstream>
#include <vector>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <bcrypt.h>

namespace {
constexpr int window = 256;
constexpr int first = 128;
constexpr int last = 254;
using Tokens = std::array<llama_token, window>;
using Rows = std::array<const float *, last - first + 1>;
static_assert(std::endian::native == std::endian::little && sizeof(llama_token) == 4);
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

int fail(int code, const char * message) {
    std::cerr << "qwen3_logits: " << message << '\n';
    return code;
}

bool read_text(const char * path, std::string & text) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    const std::streamoff bytes = in.tellg();
    if (bytes <= 0 || bytes > INT32_MAX) return false;
    text.resize(static_cast<size_t>(bytes));
    if (!in.seekg(0).read(text.data(), bytes) || in.peek() != EOF || in.bad()) return false;
    return MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(),
                               static_cast<int>(bytes), nullptr, 0) > 0;
}

bool verify_prefix(const llama_vocab * vocab, const std::string & text, const Tokens & ids) {
    // Truncating the bytes before tokenization can change the last BPE merge.
    const auto bytes = static_cast<int32_t>(text.size());
    const int32_t required = llama_tokenize(vocab, text.data(), bytes, nullptr, 0, false, false);
    if (required == INT32_MIN || required > -window) return false;
    std::vector<llama_token> all(-required);
    return llama_tokenize(vocab, text.data(), bytes, all.data(), -required, false, false) == -required &&
           std::equal(ids.begin(), ids.end(), all.begin());
}

bool trace_matmul(ggml_tensor * t, bool ask, void * user_data) {
    if (!ask || t->op != GGML_OP_MUL_MAT || !t->src[0]) return false;
    // The scheduler can wrap a copied weight as backend#name#copy or split#backend#name.
    std::string_view name = t->src[0]->name;
    while (!name.empty()) {
        const auto sep = name.find('#');
        const auto part = name.substr(0, sep);
        if (part.ends_with(".weight")) {
            const char * backend = !t->buffer ? "unknown" :
                ggml_backend_buffer_is_host(t->buffer) ? "CPU" : ggml_backend_buffer_name(t->buffer);
            std::fprintf(static_cast<std::FILE *>(user_data), "qwen3_matmul weight=%.*s backend=%s\n",
                         static_cast<int>(part.size()), part.data(), backend);
            break;
        }
        if (sep == std::string_view::npos) break;
        name.remove_prefix(sep + 1);
    }
    // Never request tensor data. The pinned scheduler still synchronizes per split.
    return false;
}

bool decode(llama_context * ctx, const Tokens & ids, int32_t n_vocab, Rows & rows) {
    llama_batch_ext_ptr batch(llama_batch_ext_init(ctx));
    if (!batch) return false;
    for (llama_pos pos = 0; pos < window; ++pos) {
        const auto idx = llama_batch_ext_add_token(batch.get(), 0, ids[pos]);
        if (idx != pos || !llama_batch_ext_set_pos(batch.get(), idx, &pos) ||
            !llama_batch_ext_set_output_logits(batch.get(), idx, pos >= first && pos <= last)) {
            return false;
        }
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) return false;
    for (int pos = first; pos <= last; ++pos) {
        // Positive indices are original batch positions, not packed output row numbers.
        const float * row = llama_get_logits_ith(ctx, pos);
        if (!row || !std::all_of(row, row + n_vocab, [](float x) { return std::isfinite(x); })) {
            return false;
        }
        rows[pos - first] = row;
    }
    return true;
}

using Sha256 = std::array<UCHAR, 32>;

std::string hex_digest(const Sha256 & bytes) {
    std::ostringstream result;
    result << std::hex << std::setfill('0');
    for (UCHAR byte : bytes) result << std::setw(2) << unsigned(byte);
    return result.str();
}

bool write_rows(HANDLE out, const Rows & rows, int32_t n_vocab, const Tokens & ids, int index) {
    const size_t bytes = sizeof(float) * static_cast<size_t>(n_vocab);
    if (bytes > MAXDWORD) return false;
    Sha256 ids_hash{}, logits_hash{};
    std::unique_ptr<void, decltype(&BCryptDestroyHash)> hash(nullptr, BCryptDestroyHash);
    if (index >= 0) {
        // BCrypt input buffers are read-only despite the API's non-const signature.
        auto * tokens = reinterpret_cast<PUCHAR>(const_cast<llama_token *>(ids.data()));
        if (!BCRYPT_SUCCESS(BCryptHash(BCRYPT_SHA256_ALG_HANDLE, nullptr, 0, tokens,
                                      window * sizeof(llama_token), ids_hash.data(), 32))) return false;
        BCRYPT_HASH_HANDLE handle = nullptr;
        if (!BCRYPT_SUCCESS(BCryptCreateHash(BCRYPT_SHA256_ALG_HANDLE, &handle,
                                             nullptr, 0, nullptr, 0, 0))) return false;
        hash.reset(handle);
    }
    for (const float * row : rows) {
        DWORD written = 0;
        if (!WriteFile(out, row, static_cast<DWORD>(bytes), &written, nullptr) || written != bytes) {
            return false;
        }
        if (hash && !BCRYPT_SUCCESS(BCryptHashData(hash.get(),
                reinterpret_cast<PUCHAR>(const_cast<float *>(row)), written, 0))) return false;
    }
    if (hash) {
        if (!BCRYPT_SUCCESS(BCryptFinishHash(hash.get(), logits_hash.data(), 32, 0))) return false;
        std::cerr << "qwen3_digest index=" << index << " ids_sha256=" << hex_digest(ids_hash)
                  << " logits_sha256=" << hex_digest(logits_hash) << '\n';
        if (!std::cerr || std::fflush(stderr) != 0 || std::ferror(stderr)) return false;
    }
    return true;
}
} // namespace

int main(int argc, char ** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--devices") {
        Backend backend;
        select_vulkan({}, true);
        return std::cout ? 0 : 1;
    }
    constexpr auto usage = "usage: qwen3_logits --devices | MODEL GPU_LAYERS VulkanN EXPECTED_ID "
                           "TOKENS.bin LOGITS.bin [TEXT.txt | --batch N]";
    const bool batch = argc >= 8 && std::string_view(argv[7]) == "--batch";
    int count = 1;
    if (batch) {
        if (argc != 9) return fail(1, usage);
        const std::string_view n(argv[8]);
        const auto size = std::from_chars(n.data(), n.data() + n.size(), count);
        if (size.ec != std::errc{} || size.ptr != n.data() + n.size() || count < 1) return fail(1, usage);
    } else if (argc != 7 && argc != 8) return fail(1, usage);
    int gpu_layers;
    const std::string_view layers(argv[2]);
    const auto end = layers.data() + layers.size();
    const auto parsed = std::from_chars(layers.data(), end, gpu_layers);
    if (parsed.ec != std::errc{} || parsed.ptr != end || gpu_layers < -1 ||
        !std::regex_match(argv[3], std::regex("Vulkan[0-9]+")) ||
        !std::regex_match(argv[4], std::regex("luid:[0-9a-f]{16}|pci:[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}[.][0-7]")) ||
        !*argv[1] || !*argv[6]) return fail(1, usage);

    // Validate the entire input before initializing Vulkan. Keep one window in RAM.
    constexpr std::streamoff bytes = window * sizeof(llama_token);
    std::ifstream in(argv[5], std::ios::binary | std::ios::ate);
    if (in.tellg() != bytes * count || !in.seekg(0)) return fail(2, "expected 256 int32 LE tokens per window");
    Tokens ids{};
    const auto read_ids = [&] { return bool(in.read(reinterpret_cast<char *>(ids.data()), bytes)); };
    llama_token max_id = 0;
    for (int i = 0; i < count; ++i) {
        if (!read_ids()) return fail(2, "cannot read tokens");
        const auto [low, high] = std::minmax_element(ids.begin(), ids.end());
        if (*low < 0) return fail(2, "negative token");
        max_id = std::max(max_id, *high);
    }
    if (!in.seekg(0)) return fail(2, "cannot rewind tokens");
    std::string text;
    if (argc == 8 && !read_text(argv[7], text)) return fail(2, "expected a nonempty UTF-8 text file");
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
    const auto * vocab = llama_model_get_vocab(model.get());
    const auto n_vocab = llama_vocab_n_tokens(vocab);
    if (max_id >= n_vocab) return fail(5, "token outside vocabulary");
    if (argc == 8 && !verify_prefix(vocab, text, ids)) return fail(5, "GGUF/HF token prefix mismatch");

    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = window;
    cp.n_threads = cp.n_threads_batch = 6;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    cp.cb_eval = trace_matmul;
    cp.cb_eval_user_data = stderr;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    if (!ctx) return fail(6, "cannot create context");
    std::ostringstream params;
    params << "qwen3_logits device=" << argv[3] << " id=" << argv[4]
              << " requested_gpu_layers=" << gpu_layers
              << " n_ctx=" << llama_n_ctx(ctx.get()) << " n_batch=" << llama_n_batch(ctx.get())
              << " n_ubatch=" << llama_n_ubatch(ctx.get()) << " n_threads=" << llama_n_threads(ctx.get())
              << " n_threads_batch=" << llama_n_threads_batch(ctx.get())
              << " type_k=" << ggml_type_name(cp.type_k) << " type_v=" << ggml_type_name(cp.type_v)
              << " n_vocab=" << n_vocab << " first_logit=" << first << " last_logit=" << last
              << " text_verified=" << (argc == 8) << '\n';
    HANDLE out = INVALID_HANDLE_VALUE;
    int status = 0;
    for (int i = 0; i < count; ++i) {
        // The single-window path uses exactly the IDs verified against the source text.
        if (batch) {
            if (!read_ids() || std::any_of(ids.begin(), ids.end(), [n_vocab](auto id) {
                    return id < 0 || id >= n_vocab;
                })) {
                status = fail(2, "invalid batch input after preflight");
                break;
            }
            llama_memory_clear(llama_get_memory(ctx.get()), true);
            std::cerr << "qwen3_window index=" << i << '\n';
        }
        std::cerr << params.str();
        Rows rows{};
        if (!decode(ctx.get(), ids, n_vocab, rows)) {
            status = fail(7, "decode failed or invalid logits");
            break;
        }
        // CREATE_NEW protects against a race after preflight. Consume all row pointers
        // while the context still owns this window, before the next decode.
        if (i == 0) out = CreateFileA(argv[6], GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (out == INVALID_HANDLE_VALUE || !write_rows(out, rows, n_vocab, ids, batch ? i : -1)) {
            status = fail(8, "cannot create, write or hash new output");
            break;
        }
    }
    if (out != INVALID_HANDLE_VALUE && !CloseHandle(out)) return fail(8, "cannot close output");
    return status;
}
