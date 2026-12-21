#pragma once

#include "ffn_stream.hpp"
#include "gguf.hpp"

namespace quant_amd::gguf {
namespace base_detail {

inline ggml_type destination(const std::string& name, ggml_type source) {
    if (source == GGML_TYPE_F32) return GGML_TYPE_F32;
    if (source != GGML_TYPE_BF16) throw std::runtime_error("expected BF16 matrix: " + name);
    if (name.find(".ffn_") == std::string::npos) return GGML_TYPE_Q8_0;
    constexpr std::string_view promoted[] = {
        "blk.2.ffn_up.weight", "blk.6.ffn_down.weight", "blk.6.ffn_up.weight",
        "blk.35.ffn_down.weight", "blk.35.ffn_gate.weight", "blk.35.ffn_up.weight"
    };
    for (auto key : promoted) if (name == key) return GGML_TYPE_Q4_0;
    return GGML_TYPE_TRELLIS2;
}

struct Entry {
    std::string name;
    ggml_type type;
    uint64_t rows, cols, input_bytes, output_bytes;
};

// The pinned gguf writer always emits four axes. Only compact its directory,
// leaving the encoded KV bytes (including length-delimited strings) intact.
inline std::vector<char> compact(const gguf_context& context, const std::vector<Entry>& entries) {
    static_assert(GGML_MAX_DIMS == 4 && std::endian::native == std::endian::little);
    auto raw = serialize(context);
    constexpr size_t suffix = 4 + 8; // type and relative payload offset
    constexpr size_t fixed = 8 + 4 + 4 * 8 + suffix;
    size_t directory = 0;
    for (const auto& entry : entries) directory += fixed + entry.name.size();
    if (directory > raw.size()) throw std::runtime_error("invalid GGUF metadata size");

    // ggml provides the size after padding. The first descriptor can only
    // start in one of 32 positions. Verify every record before copying.
    const auto& first = entries.front().name;
    size_t start = raw.size() - directory;
    for (size_t pad = 0; ; ++pad, --start) {
        if (pad >= 32 || start < 24) throw std::runtime_error("unexpected ggml directory layout");
        uint64_t length;
        std::memcpy(&length, raw.data() + start, sizeof(length));
        if (length == first.size() && !std::memcmp(raw.data() + start + 8, first.data(), length)) break;
    }
    size_t read = start, write = start;
    for (const auto& entry : entries) {
        const size_t prefix = 8 + entry.name.size();
        uint64_t length;
        uint32_t axes;
        std::memcpy(&length, raw.data() + read, sizeof(length));
        std::memcpy(&axes, raw.data() + read + prefix, sizeof(axes));
        if (length != entry.name.size() || axes != 4 ||
            std::memcmp(raw.data() + read + 8, entry.name.data(), length))
            throw std::runtime_error("unexpected ggml tensor record");
        std::memmove(raw.data() + write, raw.data() + read, prefix);
        const uint32_t dims = entry.rows == 1 ? 1 : 2;
        std::memcpy(raw.data() + write + prefix, &dims, sizeof(dims));
        write += prefix + 4;
        read += prefix + 4;
        std::memmove(raw.data() + write, raw.data() + read, dims * 8);
        write += dims * 8;
        read += 4 * 8;
        std::memmove(raw.data() + write, raw.data() + read, suffix);
        write += suffix;
        read += suffix;
    }
    raw.resize(write);
    raw.resize((write + 31) / 32 * 32, '\0');
    return raw;
}

// No seeking or putback. Count only bytes extracted from this tensor.
// Keep failures sticky even if the callback clears its stream state.
class TensorSource final : public std::streambuf {
    std::istream& source;
    uint64_t remaining;
    bool failed = false;
public:
    TensorSource(std::istream& input, uint64_t bytes) : source(input), remaining(bytes) {}
    bool complete() const { return !failed && remaining == 0 && source.good(); }
private:
    std::streamsize xsgetn(char* data, std::streamsize count) override {
        if (failed || count < 0 || static_cast<uint64_t>(count) > remaining) {
            failed = true;
            return 0;
        }
        source.read(data, count);
        const auto read = source.gcount();
        failed = read != count;
        remaining -= static_cast<uint64_t>(read);
        return read;
    }
    int_type underflow() override {
        return failed || !remaining ? traits_type::eof() : source.peek();
    }
    int_type uflow() override {
        char byte;
        return xsgetn(&byte, 1) == 1 ? traits_type::to_int_type(byte) : traits_type::eof();
    }
    pos_type seekoff(off_type, std::ios::seekdir, std::ios::openmode) override {
        failed = true;
        return pos_type(off_type(-1));
    }
    pos_type seekpos(pos_type, std::ios::openmode) override {
        failed = true;
        return pos_type(off_type(-1));
    }
};

// Count completed writes independently of the callback's return value.
class TensorSink final : public std::streambuf {
    std::ostream& out;
    uint64_t remaining;
    bool failed = false;
public:
    TensorSink(std::ostream& output, uint64_t bytes) : out(output), remaining(bytes) {}
    bool complete() const { return !failed && remaining == 0 && out.good(); }
private:
    std::streamsize xsputn(const char* data, std::streamsize count) override {
        if (failed || count < 0 || static_cast<uint64_t>(count) > remaining || !out.write(data, count)) {
            failed = true;
            return 0;
        }
        remaining -= static_cast<uint64_t>(count);
        return count;
    }
    int_type overflow(int_type value) override {
        if (traits_type::eq_int_type(value, traits_type::eof())) return traits_type::not_eof(value);
        const char byte = traits_type::to_char_type(value);
        return xsputn(&byte, 1) == 1 ? value : traits_type::eof();
    }
};

inline uint64_t copy_f32(std::istream& source, std::ostream& output, const Entry& entry) {
    if (entry.rows != 1 || entry.cols > 4096) throw std::runtime_error("invalid F32 vector");
    std::vector<float> raw(entry.cols);
    auto* data = reinterpret_cast<char*>(raw.data());
    const auto size = static_cast<std::streamsize>(raw.size() * sizeof(float));
    if (!source.read(data, size) ||
        !std::all_of(raw.begin(), raw.end(), [](float v) { return std::isfinite(v); }) ||
        !output.write(data, size)) throw std::runtime_error("invalid F32 payload or I/O error");
    return static_cast<uint64_t>(size);
}

struct Layout {
    std::vector<Entry> entries;
    std::vector<char> header;
    uint64_t payload = 0;

    // Model has already validated names, shapes, extents and metadata.
    explicit Layout(const gguf_context& source) {
        if (gguf_get_n_tensors(&source) != 399 || gguf_get_alignment(&source) != 32)
            throw std::runtime_error("invalid BF16 directory");
        // Clone via ggml serialization. gguf_set_kv would truncate embedded NULs.
        const auto bytes = serialize(source);
        Context copy(gguf_init_from_buffer(bytes.data(), bytes.size(), {true, nullptr}), gguf_free);
        if (!copy || gguf_remove_key(copy.get(), "general.file_type") < 0)
            throw std::runtime_error("invalid BF16 header");
        gguf_set_val_str(copy.get(), "trellis.encoder", "h64-beam4-q4");
        for (int64_t i = 0; i < 399; ++i) {
            const auto* name = gguf_get_tensor_name(&source, i);
            const auto* ne = gguf_get_tensor_ne(&source, i);
            const auto type = destination(name, gguf_get_tensor_type(&source, i));
            gguf_set_tensor_type(copy.get(), name, type);
            const auto count = gguf_get_tensor_size(copy.get(), i);
            if (!count || count % 32 || gguf_get_tensor_offset(copy.get(), i) != payload ||
                !fits(UINT64_MAX, payload, count)) throw std::runtime_error("invalid output extent");
            entries.push_back({name, type, static_cast<uint64_t>(ne[1]), static_cast<uint64_t>(ne[0]),
                               gguf_get_tensor_size(&source, i), count});
            payload += count;
        }
        header = compact(*copy, entries);
        if (!fits(UINT64_MAX, payload, header.size())) throw std::runtime_error("GGUF size overflow");
    }

    uint64_t size_bytes() const { return payload + header.size(); }

    void verify_header(std::istream& reopened) const {
        CompareBuffer check(reopened);
        const auto count = static_cast<std::streamsize>(header.size());
        if (check.sputn(header.data(), count) != count)
            throw std::runtime_error("truncated or mismatched base GGUF header");
    }

    uint64_t write(auto&& open, std::ostream& out, auto&& trellis) const {
        if (!out.write(header.data(), static_cast<std::streamsize>(header.size())))
            throw std::runtime_error("GGUF header write failed");
        for (const auto& t : entries) {
            try {
                TensorSource source(open(t.name), t.input_bytes);
                std::istream in(&source);
                TensorSink sink(out, t.output_bytes);
                std::ostream bounded(&sink);
                uint64_t count;
                switch (t.type) {
                case GGML_TYPE_F32: count = copy_f32(in, bounded, t); break;
                case GGML_TYPE_Q8_0: count = stream_q8_0(in, bounded, t.rows, t.cols); break;
                case GGML_TYPE_Q4_0: count = stream_ffn(in, bounded, t.rows, t.cols, t.type); break;
                case GGML_TYPE_TRELLIS2: count = trellis(in, bounded, t.rows, t.cols); break;
                default: throw std::runtime_error("unexpected target");
                }
                if (!in || !bounded || !source.complete() || !sink.complete() || count != t.output_bytes)
                    throw std::runtime_error("incomplete or mis-sized tensor");
            } catch (const std::exception& e) {
                throw std::runtime_error(t.name + ": " + e.what());
            }
        }
        return size_bytes();
    }
};

} // namespace base_detail

// The source must outlive the plan. Write to a new empty staging stream,
// close it and validate it with the reader before publication.
class BasePlan {
    Model& source;
    base_detail::Layout layout;
public:
    explicit BasePlan(Model& bf16)
        : source(bf16), layout(bf16.profile == Profile::bf16 ? bf16.header()
                                : throw std::runtime_error("base profile requires BF16")) {}
    uint64_t size_bytes() const { return layout.size_bytes(); }
    void verify_header(std::istream& reopened) const { layout.verify_header(reopened); }
    uint64_t write(std::ostream& output, auto&& trellis) const {
        return layout.write([&](const std::string& name) -> std::istream& {
            return source.open_tensor(name);
        }, output, trellis);
    }
};

} // namespace quant_amd::gguf
