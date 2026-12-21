#pragma once

#include "ffn_stream.hpp"
#include "q8_stream.hpp"
#include "range.hpp"
#include <gguf.h>

#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_set>

namespace quant_amd::gguf {

using Context = std::unique_ptr<gguf_context, decltype(&gguf_free)>;
enum class Profile { bf16, fisher, base };

struct Tensor {
    int64_t index;
    uint64_t cols, rows, offset, bytes;
    ggml_type type;
};
using Directory = std::map<std::string, Tensor>;

inline std::vector<char> serialize(const gguf_context& context) {
    std::vector<char> bytes(gguf_get_meta_size(&context));
    gguf_get_meta_data(&context, bytes.data());
    return bytes;
}

inline void validate_metadata(const gguf_context& context, Profile profile) {
    const auto* c = &context;
    auto fail = [](const char* name) {
        throw std::runtime_error(std::string("unsupported Qwen3 metadata: ") + name);
    };
    auto key = [&](const char* name, gguf_type type) {
        const auto id = gguf_find_key(c, name);
        if (id < 0 || gguf_get_kv_type(c, id) != type) fail(name);
        return id;
    };
    auto text = [&](const char* name, std::string_view expected) {
        if (gguf_get_val_str(c, key(name, GGUF_TYPE_STRING)) != expected) fail(name);
    };
    auto u32 = [&](const char* name, uint32_t expected) {
        if (gguf_get_val_u32(c, key(name, GGUF_TYPE_UINT32)) != expected) fail(name);
    };
    auto flag = [&](const char* name, bool expected) {
        if (gguf_get_val_bool(c, key(name, GGUF_TYPE_BOOL)) != expected) fail(name);
    };
    auto array = [&](const char* name, gguf_type type, size_t count) {
        const auto id = key(name, GGUF_TYPE_ARRAY);
        if (gguf_get_arr_type(c, id) != type || gguf_get_arr_n(c, id) != count) fail(name);
        return id;
    };
    text("general.architecture", "qwen3");
    text("general.type", "model");
    u32("general.quantization_version", 2);
    if (profile == Profile::bf16) {
        u32("general.file_type", 32);
        if (gguf_find_key(c, "trellis.encoder") >= 0) fail("trellis.encoder");
    } else {
        text("trellis.encoder", profile == Profile::base ? "h64-beam4-q4" : "fisher-t2-q4");
        if (gguf_find_key(c, "general.file_type") >= 0) fail("general.file_type");
    }
    u32("qwen3.block_count", 36);
    u32("qwen3.context_length", 40960);
    u32("qwen3.embedding_length", 4096);
    u32("qwen3.feed_forward_length", 12288);
    u32("qwen3.attention.head_count", 32);
    u32("qwen3.attention.head_count_kv", 8);
    u32("qwen3.attention.key_length", 128);
    u32("qwen3.attention.value_length", 128);
    if (gguf_get_val_f32(c, key("qwen3.rope.freq_base", GGUF_TYPE_FLOAT32)) != 1000000.f ||
        gguf_get_val_f32(c, key("qwen3.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32)) != 1e-6f)
        fail("RoPE or RMS norm");
    text("tokenizer.ggml.model", "gpt2");
    text("tokenizer.ggml.pre", "qwen2");
    u32("tokenizer.ggml.bos_token_id", 151643);
    u32("tokenizer.ggml.padding_token_id", 151643);
    u32("tokenizer.ggml.eos_token_id", 151645);
    flag("tokenizer.ggml.add_bos_token", false);
    flag("tokenizer.ggml.add_eos_token", false);
    flag("tokenizer.ggml.normalizer.nfc", true);
    flag("tokenizer.ggml.clean_spaces", false);
    if (!*gguf_get_val_str(c, key("tokenizer.chat_template", GGUF_TYPE_STRING))) fail("chat template");
    const auto tokens = array("tokenizer.ggml.tokens", GGUF_TYPE_STRING, 151936);
    const auto kinds = array("tokenizer.ggml.token_type", GGUF_TYPE_INT32, 151936);
    const auto merges = array("tokenizer.ggml.merges", GGUF_TYPE_STRING, 151387);
    for (const auto id : {tokens, merges}) {
        std::unordered_set<std::string_view> unique;
        const auto count = gguf_get_arr_n(c, id);
        unique.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            std::string_view value = gguf_get_arr_str(c, id, i);
            if (value.empty() || !unique.insert(value).second) fail("empty or duplicate vocabulary entry");
        }
    }
    // Pinned Qwen3-8B IDs, including control token 151645. Histograms
    // alone would accept swapping that type with a normal vocabulary ID.
    constexpr std::array<std::pair<size_t, uint32_t>, 6> ranges{{
        {151643, 1}, {151657, 3}, {151659, 4}, {151665, 3}, {151669, 4}, {151936, 5}
    }};
    const auto* raw = static_cast<const char*>(gguf_get_arr_data(c, kinds));
    size_t i = 0;
    for (const auto& [end, expected] : ranges) {
        for (; i < end; ++i) {
            uint32_t type;
            std::memcpy(&type, raw + i * sizeof(type), sizeof(type));
            if (type != expected) fail("token type");
        }
    }
    if (std::strcmp(gguf_get_arr_str(c, tokens, 151643), "<|endoftext|>") ||
        std::strcmp(gguf_get_arr_str(c, tokens, 151644), "<|im_start|>") ||
        std::strcmp(gguf_get_arr_str(c, tokens, 151645), "<|im_end|>")) fail("special tokens");
}

inline Directory inspect(const gguf_context& context, uint64_t size, Profile profile) {
    static_assert(GGML_TYPE_TRELLIS2 == 142);
    const auto* c = &context;
    const auto start = gguf_get_data_offset(c);
    if (gguf_get_version(c) != 3 || gguf_get_alignment(c) != 32 || !start || start % 32 ||
        start > size || gguf_get_n_tensors(c) != 399)
        throw std::runtime_error("expected aligned Qwen3-8B GGUF v3 with 399 tensors");
    validate_metadata(context, profile);
    Directory tensors;
    uint64_t next = 0;
    for (int64_t id = 0; id < 399; ++id) {
        const auto offset = gguf_get_tensor_offset(c, id);
        const auto bytes = gguf_get_tensor_size(c, id);
        const auto* ne = gguf_get_tensor_ne(c, id);
        const std::string name = gguf_get_tensor_name(c, id);
        // All 399 expected payloads are already multiples of the alignment.
        if (offset != next || bytes % 32 || !fits(size - start, offset, bytes) ||
            ne[0] <= 0 || ne[1] <= 0 || ne[2] != 1 || ne[3] != 1)
            throw std::runtime_error("invalid tensor extent: " + name);
        Tensor t{id, static_cast<uint64_t>(ne[0]), static_cast<uint64_t>(ne[1]),
                 start + offset, bytes, gguf_get_tensor_type(c, id)};
        if (!tensors.emplace(name, t).second) throw std::runtime_error("duplicate tensor: " + name);
        next += bytes;
    }
    if (next != size - start) throw std::runtime_error("unexpected GGUF file length");
    auto expect = [&](const std::string& base, uint64_t cols, uint64_t rows, ggml_type type) {
        const auto pos = tensors.find(base + ".weight");
        if (pos == tensors.end() || pos->second.cols != cols || pos->second.rows != rows ||
            pos->second.type != type || pos->second.bytes != rows * ggml_row_size(type, static_cast<int64_t>(cols)))
            throw std::runtime_error("unexpected or missing tensor: " + base);
    };
    const auto matrix = profile == Profile::bf16 ? GGML_TYPE_BF16 : GGML_TYPE_Q8_0;
    expect("token_embd", 4096, 151936, matrix);
    expect("output", 4096, 151936, matrix);
    expect("output_norm", 4096, 1, GGML_TYPE_F32);
    for (int layer = 0; layer < 36; ++layer) {
        const auto p = "blk." + std::to_string(layer) + ".";
        expect(p + "attn_norm", 4096, 1, GGML_TYPE_F32);
        expect(p + "ffn_norm", 4096, 1, GGML_TYPE_F32);
        expect(p + "attn_k_norm", 128, 1, GGML_TYPE_F32);
        expect(p + "attn_q_norm", 128, 1, GGML_TYPE_F32);
        expect(p + "attn_k", 4096, 1024, matrix);
        expect(p + "attn_v", 4096, 1024, matrix);
        expect(p + "attn_q", 4096, 4096, matrix);
        expect(p + "attn_output", 4096, 4096, matrix);
        auto ffn = [&](bool promoted) {
            if (profile == Profile::bf16) return GGML_TYPE_BF16;
            return promoted ? GGML_TYPE_Q4_0 : GGML_TYPE_TRELLIS2;
        };
        expect(p + "ffn_gate", 4096, 12288, ffn(layer == 35));
        expect(p + "ffn_up", 4096, 12288, ffn(layer == 2 || layer == 6 || layer == 35));
        expect(p + "ffn_down", 12288, 4096, ffn(layer == 6 || layer == 35));
    }
    return tensors;
}

class Model {
    std::ifstream input;
    Context context{nullptr, gguf_free};

    Directory load(const std::filesystem::path& path) {
        if (!input) throw std::runtime_error("cannot open GGUF");
        const auto length = input.tellg();
        if (length < 24) throw std::runtime_error("truncated GGUF");
        const auto utf8 = path.u8string();
        context.reset(gguf_init_from_file(reinterpret_cast<const char*>(utf8.c_str()), {true, nullptr}));
        if (!context) throw std::runtime_error("cannot parse GGUF header");
        return inspect(*context, static_cast<uint64_t>(length), profile);
    }
public:
    const Profile profile;
    const Directory tensors;

    Model(const std::filesystem::path& path, Profile kind)
        : input(path, std::ios::binary | std::ios::ate), profile(kind), tensors(load(path)) {}

    const gguf_context& header() const { return *context; }
    std::istream& open_tensor(const std::string& name) {
        const auto offset = tensors.at(name).offset;
        if (!input.seekg(static_cast<std::streamoff>(offset))) throw std::runtime_error("cannot seek " + name);
        return input;
    }
};

// Compare writes as they arrive, without storing a second model.
class CompareBuffer final : public std::streambuf {
    std::istream& expected;
    std::array<char, 8192> buffer;
public:
    explicit CompareBuffer(std::istream& reference) : expected(reference) {}
    std::streamsize xsputn(const char* data, std::streamsize count) override {
        for (std::streamsize done = 0; done < count;) {
            const auto part = (std::min)(count - done, static_cast<std::streamsize>(buffer.size()));
            if (!expected.read(buffer.data(), part) ||
                std::memcmp(data + done, buffer.data(), static_cast<size_t>(part)) != 0)
                return done;
            done += part;
        }
        return count;
    }
};

inline uint64_t compare_payload(std::istream& input, std::istream& reference,
                                uint64_t rows, uint64_t cols, ggml_type type) {
    CompareBuffer buffer(reference);
    std::ostream output(&buffer);
    if (type == GGML_TYPE_Q8_0) return stream_q8_0(input, output, rows, cols);
    if (type == GGML_TYPE_Q4_0) return stream_ffn(input, output, rows, cols, type);
    if (type != GGML_TYPE_F32 || rows != 1 || !cols || cols > 4096)
        throw std::runtime_error("expected F32 vector, Q4_0 FFN or Q8_0 matrix");
    std::vector<float> raw(cols);
    const auto count = static_cast<std::streamsize>(cols * sizeof(float));
    auto* data = reinterpret_cast<char*>(raw.data());
    if (!input.read(data, count) ||
        !std::all_of(raw.begin(), raw.end(), [](float value) { return std::isfinite(value); }) ||
        !output.write(data, count))
        throw std::runtime_error("F32 mismatch or truncated data");
    return static_cast<uint64_t>(count);
}

struct Report { uint64_t q8 = 0, q4 = 0, f32 = 0, bytes = 0; };

// Compare the serialized metadata and tensor order, normalizing only the
// profile tag, output types and their derived offsets. gguf_set_kv would
// truncate length-prefixed strings at the first embedded NUL.
inline bool same_metadata(const gguf_context& source, const gguf_context& product) {
    auto normalized = [](const gguf_context& header, const char* differing_key) {
        const auto raw = serialize(header);
        Context copy(gguf_init_from_buffer(raw.data(), raw.size(), {true, nullptr}), gguf_free);
        if (!copy || gguf_remove_key(copy.get(), differing_key) < 0)
            throw std::runtime_error("invalid GGUF metadata");
        return copy;
    };
    auto bf = normalized(source, "general.file_type");
    auto out = normalized(product, "trellis.encoder");
    if (gguf_get_n_tensors(bf.get()) != gguf_get_n_tensors(out.get())) return false;
    for (int64_t i = 0; i < gguf_get_n_tensors(bf.get()); ++i) {
        const auto name = gguf_get_tensor_name(&source, i);
        if (std::string_view(name) != gguf_get_tensor_name(out.get(), i)) return false;
        gguf_set_tensor_type(out.get(), name, gguf_get_tensor_type(&source, i));
    }
    return serialize(*bf) == serialize(*out);
}

inline Report compare(Model& source, Model& pilot) {
    if (source.profile != Profile::bf16 || pilot.profile == Profile::bf16)
        throw std::runtime_error("expected BF16 source and quantized reference");
    if (!same_metadata(source.header(), pilot.header()))
        throw std::runtime_error("inconsistent source and pilot metadata");
    Report result;
    for (const auto& [name, t] : pilot.tensors) {
        if (t.type == GGML_TYPE_TRELLIS2) continue;
        try {
            const auto bytes = compare_payload(source.open_tensor(name), pilot.open_tensor(name),
                                               t.rows, t.cols, t.type);
            if (bytes != t.bytes) throw std::runtime_error("wrong payload size");
            result.bytes += bytes;
            if (t.type == GGML_TYPE_Q8_0) ++result.q8;
            else if (t.type == GGML_TYPE_Q4_0) ++result.q4;
            else ++result.f32;
        } catch (const std::exception& e) {
            throw std::runtime_error(name + ": comparison failed: " + e.what());
        }
    }
    if (result.q8 != 146 || result.q4 != 6 || result.f32 != 145)
        throw std::runtime_error("incomplete comparison");
    return result;
}

} // namespace quant_amd::gguf
