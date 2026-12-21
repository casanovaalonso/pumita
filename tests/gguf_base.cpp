#include "quant/gguf_base.hpp"

#include <iostream>
#include <sstream>

namespace {
using namespace quant_amd::gguf;

void check(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

template<class F> void reject(F fn) {
    try { fn(); }
    catch (const std::runtime_error&) { return; }
    throw std::runtime_error("expected rejection");
}

// Same 399 names and types as the production input, but just one or two
// rows each for testing the streaming loop without creating a model.
Context fixture(bool full) {
    Context c(gguf_init_empty(), gguf_free);
    gguf_set_val_u32(c.get(), "general.file_type", 32);
    gguf_set_val_str(c.get(), "general.architecture", "qwen3");
    const char* words[] = {"first", "second"};
    gguf_set_arr_str(c.get(), "tokens", words, 2);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({400 * ggml_tensor_overhead(), nullptr, true}), ggml_free);
    auto add = [&](std::string name, int cols, int rows = 1) {
        const auto type = rows == 1 ? GGML_TYPE_F32 : GGML_TYPE_BF16;
        if (!full && rows != 1) rows = 2;
        auto* t = ggml_new_tensor_2d(ctx.get(), type, cols, rows);
        gguf_add_tensor(c.get(), ggml_set_name(t, (name + ".weight").c_str()));
    };
    add("token_embd", 4096, 151936);
    add("output_norm", 4096);
    add("output", 4096, 151936);
    for (int layer = 0; layer < 36; ++layer) {
        const auto p = "blk." + std::to_string(layer) + ".";
        add(p + "attn_norm", 4096);
        add(p + "ffn_norm", 4096);
        add(p + "attn_q_norm", 128);
        add(p + "attn_k_norm", 128);
        add(p + "attn_k", 4096, 1024);
        add(p + "attn_v", 4096, 1024);
        add(p + "attn_q", 4096, 4096);
        add(p + "attn_output", 4096, 4096);
        add(p + "ffn_gate", 4096, 12288);
        add(p + "ffn_up", 4096, 12288);
        add(p + "ffn_down", 12288, 4096);
    }
    return c;
}

Context reopen(const std::vector<char>& bytes) {
    Context c(gguf_init_from_buffer(bytes.data(), bytes.size(), {true, nullptr}), gguf_free);
    check(bool(c), "failed to reopen GGUF");
    return c;
}

void test_layout() {
    auto c = fixture(true);
    for (size_t pad = 0; pad < 32; ++pad) {
        gguf_set_val_str(c.get(), "pad", std::string(pad, 'x').c_str());
        const auto original = serialize(*c);
        base_detail::Layout plan(*c);
        check(original == serialize(*c), "source mutation");
        auto header = reopen(plan.header);
        const auto* h = header.get();
        check(gguf_get_n_tensors(h) == 399 && gguf_get_n_kv(h) == 4, "wrong field count");
        check(gguf_find_key(h, "general.file_type") < 0, "stale file type");
        const auto encoder = gguf_find_key(h, "trellis.encoder");
        check(encoder >= 0 && std::string_view(gguf_get_val_str(h, encoder)) == "h64-beam4-q4",
              "wrong encoder");
        const auto tokens = gguf_find_key(h, "tokens");
        check(tokens >= 0 && std::string_view(gguf_get_arr_str(h, tokens, 1)) == "second", "metadata lost");
        check(plan.size_bytes() == plan.header.size() + 4547720224ull - 5956640ull, "wrong payload size");
        check(gguf_get_data_offset(h) == plan.header.size(), "wrong data offset");
        for (int64_t i = 0; i < 399; ++i) {
            const std::string name = gguf_get_tensor_name(h, i);
            check(name == gguf_get_tensor_name(c.get(), i), "order changed");
            const auto* ne = gguf_get_tensor_ne(h, i);
            const auto* before = gguf_get_tensor_ne(c.get(), i);
            check(ne[0] == before[0] && ne[1] == before[1], "shape changed");
            auto it = std::search(plan.header.begin(), plan.header.end(), name.begin(), name.end());
            check(it != plan.header.end(), "missing name");
            uint32_t dims;
            std::memcpy(&dims, &*(it + name.size()), sizeof(dims));
            check(dims == (ne[1] == 1 ? 1u : 2u), "dummy axes retained");
        }
        for (const auto* name : {"blk.2.ffn_up.weight", "blk.6.ffn_down.weight", "blk.6.ffn_up.weight",
                                 "blk.35.ffn_down.weight", "blk.35.ffn_up.weight", "blk.35.ffn_gate.weight"})
            check(gguf_get_tensor_type(h, gguf_find_tensor(h, name)) == GGML_TYPE_Q4_0, "Q4 mask");
    }
    gguf_set_tensor_type(c.get(), "output.weight", GGML_TYPE_F16);
    reject([&] { base_detail::Layout invalid(*c); });
}

void test_binary_metadata() {
    auto c = fixture(false);
    auto raw = serialize(*c);
    const std::string word = "second";
    auto it = std::search(raw.begin(), raw.end(), word.begin(), word.end());
    check(it != raw.end(), "missing token");
    it[1] = '\0';
    const auto parsed = reopen(raw);
    base_detail::Layout plan(*parsed);
    const std::string binary("s\0cond", 6);
    check(std::search(plan.header.begin(), plan.header.end(), binary.begin(), binary.end())
              != plan.header.end(), "embedded NUL truncated");
    const auto product = reopen(plan.header);
    check(same_metadata(*parsed, *product), "unexpected metadata difference");
    it[5] = 'X';
    const auto mismatch = reopen(raw);
    check(!same_metadata(*mismatch, *product), "ignored byte following an embedded NUL");
}

void test_stream_bounds() {
    std::istringstream input("abcdNEXT");
    base_detail::TensorSource source(input, 4);
    std::istream limited(&source);
    char data[4];
    check(limited.read(data, 4) && std::string_view(data, 4) == "abcd" && source.complete(),
          "bounded row not consumed");
    check(limited.rdbuf()->sgetn(data, 1) == 0 && !source.complete() && input.peek() == 'N',
          "overread crossed tensor boundary");
    std::ostringstream output;
    base_detail::TensorSink sink(output, 4);
    check(sink.sputn("abcde", 5) == 0 && sink.sputn("abcd", 4) == 0 &&
          !sink.complete() && output.str().empty(), "direct oversized write not sticky");
}

void test_write() {
    auto c = fixture(false);
    base_detail::Layout plan(*c);
    std::istringstream input;
    bool bad_float = false;
    auto open = [&](const std::string& name) -> std::istream& {
        const auto id = gguf_find_tensor(c.get(), name.c_str());
        std::string data(gguf_get_tensor_size(c.get(), id), '\0');
        if (gguf_get_tensor_type(c.get(), id) == GGML_TYPE_F32)
            data.replace(0, 4, bad_float ? "\x00\x00\xc0\x7f" : "\x00\x00\x80\xbf", 4);
        input.clear();
        input.str(data);
        return input;
    };
    int calls = 0;
    auto encode = [&](std::istream& in, std::ostream& out, uint64_t rows, uint64_t cols) {
        ++calls;
        in.ignore(static_cast<std::streamsize>(rows * cols * 2));
        std::string packed(rows * cols / 64 * 18, '\0');
        for (size_t j = 1; j < packed.size(); j += 18) packed[j] = 0x3c;
        out.write(packed.data(), static_cast<std::streamsize>(packed.size()));
        return packed.size();
    };
    std::ostringstream out;
    check(plan.write(open, out, encode) == plan.size_bytes(), "wrong reported length");
    const auto bytes = out.str();
    check(calls == 102 && bytes.size() == plan.size_bytes(), "incomplete stream");
    std::istringstream reopened(bytes);
    plan.verify_header(reopened);
    check(reopened.tellg() == static_cast<std::streamoff>(plan.header.size()), "read past header");
    std::string header(plan.header.begin(), plan.header.end());
    for (size_t pos : {size_t{0}, header.size() / 2, header.size() - 1}) {
        header[pos] ^= 1;
        std::istringstream changed(header);
        reject([&] { plan.verify_header(changed); });
        header[pos] ^= 1;
    }
    std::istringstream truncated(header.substr(0, header.size() - 1));
    reject([&] { plan.verify_header(truncated); });
    auto h = reopen(plan.header);
    for (int64_t i = 0; i < 399; ++i) {
        const auto p = plan.header.size() + gguf_get_tensor_offset(h.get(), i);
        const auto type = gguf_get_tensor_type(h.get(), i);
        if (type == GGML_TYPE_F32) check(bytes.compare(p, 4, "\x00\x00\x80\xbf", 4) == 0, "F32");
        else if (type == GGML_TYPE_Q8_0) check(bytes[p+2] == 0, "Q8");
        else if (type == GGML_TYPE_Q4_0) check(static_cast<unsigned char>(bytes[p+2]) == 0x88, "Q4");
        else check(type == GGML_TYPE_TRELLIS2 && bytes[p+1] == 0x3c, "Trellis");
    }
    std::ostringstream broken;
    broken.setstate(std::ios::badbit);
    reject([&] { plan.write(open, broken, encode); });
    for (int failure = 0; failure < 7; ++failure) {
        std::ostringstream partial;
        reject([&] {
            plan.write(open, partial, [&](std::istream& in, std::ostream& dest, uint64_t r, uint64_t n) {
                const auto input_size = static_cast<std::streamsize>(r * n * 2);
                if (failure == 4) {
                    in.seekg(input_size, std::ios::cur);
                    in.clear();
                } else if (failure != 0) in.ignore(input_size);
                const auto expected = r * n / 64 * 18;
                if (failure != 1) dest << std::string(expected, '\0');
                if (failure == 3) dest.put('x');
                if (failure == 5) dest.rdbuf()->sputn("x", 1);
                if (failure == 6) {
                    char extra;
                    in.rdbuf()->sgetn(&extra, 1);
                }
                return failure == 2 ? 0 : expected;
            });
        });
    }
    bad_float = true;
    std::ostringstream invalid;
    reject([&] { plan.write(open, invalid, encode); });
}
}

int main() try {
    test_layout();
    test_binary_metadata();
    test_stream_bounds();
    test_write();
    std::cout << "base GGUF header, 399 synthetic tensors and failure controls passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
