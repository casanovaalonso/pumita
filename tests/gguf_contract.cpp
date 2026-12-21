#include "quant/gguf.hpp"
#include <iostream>
#include <sstream>

namespace {
using namespace quant_amd::gguf;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class F> void reject(F test) {
    try { test(); }
    catch (const std::runtime_error&) { return; }
    throw std::runtime_error("invalid input accepted");
}

// A full-shape header with no model weights. The test only allocates metadata.
Context fixture(bool bad_shape = false, bool swap_types = false) {
    Context c(gguf_init_empty(), gguf_free);
    gguf_set_val_str(c.get(), "general.architecture", "qwen3");
    gguf_set_val_str(c.get(), "general.type", "model");
    gguf_set_val_u32(c.get(), "general.file_type", 32);
    gguf_set_val_u32(c.get(), "general.quantization_version", 2);
    gguf_set_val_u32(c.get(), "qwen3.block_count", 36);
    gguf_set_val_u32(c.get(), "qwen3.context_length", 40960);
    gguf_set_val_u32(c.get(), "qwen3.embedding_length", 4096);
    gguf_set_val_u32(c.get(), "qwen3.feed_forward_length", 12288);
    gguf_set_val_u32(c.get(), "qwen3.attention.head_count", 32);
    gguf_set_val_u32(c.get(), "qwen3.attention.head_count_kv", 8);
    gguf_set_val_u32(c.get(), "qwen3.attention.key_length", 128);
    gguf_set_val_u32(c.get(), "qwen3.attention.value_length", 128);
    gguf_set_val_f32(c.get(), "qwen3.rope.freq_base", 1000000.f);
    gguf_set_val_f32(c.get(), "qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_str(c.get(), "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(c.get(), "tokenizer.ggml.pre", "qwen2");
    gguf_set_val_u32(c.get(), "tokenizer.ggml.bos_token_id", 151643);
    gguf_set_val_u32(c.get(), "tokenizer.ggml.padding_token_id", 151643);
    gguf_set_val_u32(c.get(), "tokenizer.ggml.eos_token_id", 151645);
    gguf_set_val_bool(c.get(), "tokenizer.ggml.add_bos_token", false);
    gguf_set_val_bool(c.get(), "tokenizer.ggml.add_eos_token", false);
    gguf_set_val_bool(c.get(), "tokenizer.ggml.normalizer.nfc", true);
    gguf_set_val_bool(c.get(), "tokenizer.ggml.clean_spaces", false);
    gguf_set_val_str(c.get(), "tokenizer.chat_template", "template");
    std::vector<std::string> storage(151936);
    std::vector<const char*> tokens(storage.size());
    for (size_t i = 0; i < tokens.size(); ++i) {
        storage[i] = "t " + std::to_string(i);
        tokens[i] = storage[i].c_str();
    }
    tokens[151643] = "<|endoftext|>";
    tokens[151644] = "<|im_start|>";
    tokens[151645] = "<|im_end|>";
    gguf_set_arr_str(c.get(), "tokenizer.ggml.tokens", tokens.data(), tokens.size());
    gguf_set_arr_str(c.get(), "tokenizer.ggml.merges", tokens.data(), 151387);
    std::vector<int32_t> kinds(tokens.size(), 1);
    std::fill_n(kinds.begin() + 151643, 14, 3);
    std::fill_n(kinds.begin() + 151657, 2, 4);
    std::fill_n(kinds.begin() + 151659, 6, 3);
    std::fill_n(kinds.begin() + 151665, 4, 4);
    std::fill_n(kinds.begin() + 151669, 267, 5);
    if (swap_types) std::swap(kinds[0], kinds[151645]);
    gguf_set_arr_data(c.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, kinds.data(), kinds.size());
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({400 * ggml_tensor_overhead(), nullptr, true}), ggml_free);
    auto add = [&](std::string name, int cols, int rows = 1) {
        auto* t = ggml_new_tensor_2d(ctx.get(), rows == 1 ? GGML_TYPE_F32 : GGML_TYPE_BF16, cols, rows);
        gguf_add_tensor(c.get(), ggml_set_name(t, (name + ".weight").c_str()));
    };
    add("token_embd", 4096, 151936);
    add("output", 4096, 151936);
    add("output_norm", 4096);
    for (int layer = 0; layer < 36; ++layer) {
        const auto p = "blk." + std::to_string(layer) + ".";
        add(p + "attn_norm", 4096);
        add(p + "ffn_norm", 4096);
        add(p + "attn_q_norm", 128);
        add(p + "attn_k_norm", 128);
        add(p + "attn_k", 4096, bad_shape ? 1023 : 1024);
        add(p + "attn_v", 4096, 1024);
        add(p + "attn_q", 4096, 4096);
        add(p + "attn_output", 4096, 4096);
        add(p + "ffn_gate", 4096, 12288);
        add(p + "ffn_up", 4096, 12288);
        add(p + "ffn_down", 12288, 4096);
    }
    return c;
}

void synthetic() {
    auto c = fixture();
    auto header = serialize(*c);
    auto parse = [&] {
        Context result(gguf_init_from_buffer(header.data(), header.size(), {true, nullptr}), gguf_free);
        if (!result) throw std::runtime_error("bad GGUF header");
        return result;
    };
    auto model = parse();
    constexpr uint64_t payload = 16388043808ull - 5956640ull;
    const auto size = payload + header.size();
    auto tensors = inspect(*model, size, Profile::bf16);
    check(tensors.size() == 399 && tensors.at("output.weight").rows == 151936, "wrong directory");
    // Rebuild A0 descriptors only, including the six fixed Q4_0 promotions.
    auto a0 = parse();
    gguf_remove_key(a0.get(), "general.file_type");
    gguf_set_val_str(a0.get(), "trellis.encoder", "fisher-t2-q4");
    for (const auto& [name, t] : tensors) {
        if (t.type == GGML_TYPE_F32) continue;
        const auto type = name.find(".ffn_") == std::string::npos ? GGML_TYPE_Q8_0 : GGML_TYPE_TRELLIS2;
        gguf_set_tensor_type(a0.get(), name.c_str(), type);
    }
    for (const auto* name : {"blk.2.ffn_up.weight", "blk.6.ffn_down.weight", "blk.6.ffn_up.weight",
                             "blk.35.ffn_down.weight", "blk.35.ffn_up.weight", "blk.35.ffn_gate.weight"})
        gguf_set_tensor_type(a0.get(), name, GGML_TYPE_Q4_0);
    auto a0_header = serialize(*a0);
    a0.reset(gguf_init_from_buffer(a0_header.data(), a0_header.size(), {true, nullptr}));
    check(bool(a0), "invalid A0 header");
    const auto a0_size = a0_header.size() + 4547720224ull - 5956640ull;
    check(inspect(*a0, a0_size, Profile::fisher).size() == 399, "invalid A0 fixture");
    reject([&] { inspect(*a0, a0_size, Profile::base); });
    gguf_set_val_str(a0.get(), "trellis.encoder", "h64-beam4-q4");
    check(inspect(*a0, a0_size, Profile::base).size() == 399, "invalid base fixture");
    reject([&] { inspect(*a0, a0_size, Profile::fisher); });
    gguf_set_val_str(a0.get(), "trellis.encoder", "fisher-t2-q4");
    gguf_set_tensor_type(a0.get(), "blk.2.ffn_up.weight", GGML_TYPE_TRELLIS2);
    gguf_set_tensor_type(a0.get(), "blk.3.ffn_up.weight", GGML_TYPE_Q4_0);
    reject([&] { inspect(*a0, a0_size, Profile::fisher); });
    reject([&] { inspect(*model, size - 1, Profile::bf16); });
    reject([&] { inspect(*model, size + 1, Profile::bf16); });
    reject([&] { inspect(*model, size, Profile::fisher); });
    reject([&] { validate_metadata(*fixture(false, true), Profile::bf16); });
    auto bad = fixture(true);
    auto bad_header = serialize(*bad);
    Context malformed(gguf_init_from_buffer(bad_header.data(), bad_header.size(), {true, nullptr}), gguf_free);
    check(bool(malformed), "malformed shape fixture");
    reject([&] { inspect(*malformed, size - 36 * 4096 * 2, Profile::bf16); });
    std::vector<int32_t> invalid_types(151936, 99);
    gguf_set_arr_data(model.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32,
                      invalid_types.data(), invalid_types.size());
    reject([&] { inspect(*model, size, Profile::bf16); });
    model = parse();
    gguf_set_val_u32(model.get(), "tokenizer.ggml.eos_token_id", 0);
    reject([&] { inspect(*model, size, Profile::bf16); });
    model = parse();
    gguf_set_val_u32(model.get(), "general.architecture", 1);
    reject([&] { inspect(*model, size, Profile::bf16); });
    model = parse();
    gguf_set_tensor_type(model.get(), "output.weight", GGML_TYPE_F16);
    reject([&] { inspect(*model, size, Profile::bf16); });
    // Locate the second descriptor in the serialized header and corrupt its offset.
    const std::string name = "output.weight";
    auto it = std::search(header.begin(), header.end(), name.begin(), name.end());
    check(it != header.end(), "missing descriptor");
    auto offset = it + name.size() + 4 + GGML_MAX_DIMS * 8 + 4;
    uint64_t saved;
    std::memcpy(&saved, &*offset, 8);
    check(saved == 151936ull * 4096 * 2, "wrong offset fixture");
    std::fill_n(offset, 8, '\0');
    reject([&] { parse(); });
    *offset = 1;
    reject([&] { parse(); });
    std::memcpy(&*offset, &saved, 8);
    std::fill_n(offset - 4, 4, char(-1));
    reject([&] { parse(); });
    header.resize(24);
    reject([&] { parse(); });
    std::istringstream input(std::string(64, '\0')), expected(std::string(34, '\0'));
    compare_payload(input, expected, 1, 32, GGML_TYPE_Q8_0);
    // Pinned ggml emits a negative-zero scale and code 8 for a zero block.
    std::string packed;
    for (int i = 0; i < 128; ++i) {
        packed.append("\x00\x80", 2);
        packed.append(16, static_cast<char>(0x88));
    }
    std::istringstream bf4(std::string(8192, '\0')), q4(packed);
    check(compare_payload(bf4, q4, 1, 4096, GGML_TYPE_Q4_0) == packed.size(), "Q4_0 payload");
    packed.back() ^= 1;
    std::istringstream bf4_again(std::string(8192, '\0')), bad4(packed);
    reject([&] { compare_payload(bf4_again, bad4, 1, 4096, GGML_TYPE_Q4_0); });
    std::istringstream x(std::string(64, '\0')), corrupted(std::string(34, '\1'));
    reject([&] { compare_payload(x, corrupted, 1, 32, GGML_TYPE_Q8_0); });
    std::istringstream v(std::string(16384, '\0')), copy(std::string(16384, '\0'));
    check(compare_payload(v, copy, 1, 4096, GGML_TYPE_F32) == 16384, "F32 copy");
    std::istringstream a("0123"), b("0124"), short_file("012");
    reject([&] { compare_payload(a, b, 1, 1, GGML_TYPE_F32); });
    a.clear();
    a.seekg(0);
    reject([&] { compare_payload(a, short_file, 1, 1, GGML_TYPE_F32); });
    const std::string nan("\x00\x00\xc0\x7f", 4);
    std::istringstream n1(nan), n2(nan);
    reject([&] { compare_payload(n1, n2, 1, 1, GGML_TYPE_F32); });
    std::cout << "synthetic GGUF contract passed\n";
}
}

int wmain(int argc, wchar_t** argv) try {
    if (argc == 1) {
        synthetic();
        return 0;
    }
    if (argc != 3) throw std::runtime_error("usage: gguf_contract <bf16> <a0>");
    Model source(argv[1], Profile::bf16);
    Model pilot(argv[2], Profile::fisher);
    const auto report = compare(source, pilot);
    std::cout << "Q8_0=" << report.q8 << " Q4_0=" << report.q4 << " F32=" << report.f32
              << " matched_bytes=" << report.bytes << " TRELLIS2_skipped=102\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
