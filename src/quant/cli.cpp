// Windows research profile, for the locked BF16 source and Trellis2 reader.
#include "device.hpp"
#include "file_digest.hpp"
#include "gguf_base.hpp"
#include "staging.hpp"
#include "trellis_stream.hpp"
#include <quant_encoder_assets.hpp>
#include <iostream>
#include <set>
#include <sstream>

namespace {
namespace fs = std::filesystem;
using namespace quant_amd;

constexpr std::string_view expected_bf16 = assets::source_sha256;
constexpr std::string_view expected_lut = assets::table_sha256;

struct Options {
    fs::path source, destination;
    std::string uuid;
};

Options parse(int argc, wchar_t** argv) {
    Options opts;
    std::set<std::wstring_view> seen;
    auto bad = [] { throw std::invalid_argument("usage: quant-amd convert --input BF16.gguf "
        "--profile qwen3-8b-base --out <new-directory> [--gpu uuid:<32 hex digits>]"); };
    if (argc != 8 && argc != 10) bad();
    for (int i = 2; i < argc; i += 2) {
        const std::wstring_view key(argv[i]), value(argv[i+1]);
        if (!seen.insert(key).second || value.empty() || value.starts_with(L"--")) bad();
        if (key == L"--input") opts.source = value;
        else if (key == L"--out") opts.destination = value;
        else if (key == L"--profile") {
            if (value != L"qwen3-8b-base") bad();
        } else if (key == L"--gpu") {
            if (value.size() != 37 || !value.starts_with(L"uuid:") ||
                value.find_first_not_of(L"0123456789abcdefABCDEF", 5) != value.npos) bad();
            for (auto c : value.substr(5))
                opts.uuid += static_cast<char>(c >= 'A' && c <= 'F' ? c + 32 : c);
        } else bad();
    }
    if (!seen.contains(L"--profile") || opts.source.empty() || opts.destination.empty()) bad();
    return opts;
}

std::string choose_adapter(const std::string& uuid) {
    std::string result;
    for (const auto& device : inventory()) {
        if (!device.discrete || !device.ready(true, true) ||
            (!uuid.empty() && device.uuid != uuid)) continue;
        if (!result.empty()) throw std::runtime_error("ambiguous device, specify --gpu uuid:<32 hex digits>");
        result = device.uuid;
    }
    if (result.size() != 32 || result.find_first_not_of("0123456789abcdef") != result.npos)
        throw std::runtime_error("no suitable Vulkan device, see quant-amd doctor --json");
    return result;
}

fs::path module_path(HMODULE module) {
    std::wstring name(32768, L'\0');
    auto n = GetModuleFileNameW(module, name.data(), static_cast<DWORD>(name.size()));
    if (n == 0 || n >= name.size()) throw std::runtime_error("cannot resolve native module");
    name.resize(n);
    return name;
}

void check_resources() {
    auto dll = GetModuleHandleW(L"ggml-base.dll");
    auto sibling = module_path(nullptr).parent_path() / "ggml-base.dll";
    if (!dll || !fs::equivalent(sibling, module_path(dll)) || PinnedFile(sibling).sha256() != assets::ggml_base)
        throw std::runtime_error("incompatible ggml-base.dll");
    auto check = [](const auto& data, std::string_view expected) {
        unsigned char bytes[32];
        if (!BCRYPT_SUCCESS(BCryptHash(BCRYPT_SHA256_ALG_HANDLE, nullptr, 0,
            reinterpret_cast<PUCHAR>(const_cast<void*>(static_cast<const void*>(data))),
            static_cast<ULONG>(sizeof(data)), bytes, sizeof(bytes))))
            throw std::runtime_error("cannot verify embedded data");
        const char* hex = "0123456789abcdef";
        for (size_t i = 0; i < 32; ++i)
            if (hex[bytes[i] >> 4] != expected[2*i] || hex[bytes[i] & 15] != expected[2*i+1])
                throw std::runtime_error("invalid embedded table or shader");
    };
    check(TrellisEncoder::table, expected_lut);
    check(assets::engine_h64, assets::engine_h64_sha256);
    check(assets::trellis_encode, assets::trellis_encode_sha256);
}

void validate_trellis(gguf::Model& model) {
    std::vector<uint16_t> buffer(9 * 4096);
    uint64_t count = 0;
    for (const auto& [name, t] : model.tensors) {
        if (t.type != GGML_TYPE_TRELLIS2) continue;
        auto& stream = model.open_tensor(name);
        for (uint64_t left = t.bytes; left;) {
            const auto part = (std::min<uint64_t>)(left, buffer.size() * sizeof(uint16_t));
            if (!stream.read(reinterpret_cast<char*>(buffer.data()), static_cast<std::streamsize>(part)) ||
                !ggml_validate_row_data(t.type, buffer.data(), part))
                throw std::runtime_error("invalid Trellis2 in " + name);
            left -= part;
        }
        ++count;
    }
    if (count != 102) throw std::runtime_error("incomplete Trellis2 output");
}

void convert(const Options& opts) {
    const auto target = fs::absolute(opts.destination);
    if (!target.has_filename() || fs::exists(target)) throw std::runtime_error("output already exists or is invalid");
    check_resources();
    PinnedFile pin(opts.source);
    if (pin.size_bytes() != 16388043808ull || pin.sha256() != expected_bf16)
        throw std::runtime_error("expected the pinned Qwen3-8B BF16 GGUF");
    gguf::Model source(opts.source, gguf::Profile::bf16);
    gguf::BasePlan plan(source);
    if (fs::space(target.parent_path()).available < plan.size_bytes() + 65536)
        throw std::runtime_error("insufficient free disk space");
    auto uuid = choose_adapter(opts.uuid);
    std::string report;
    publish_package(target, [&](std::ostream& out) {
        TrellisEncoder encoder("uuid:" + uuid);
        plan.write(out, [&](auto& in, auto& dest, uint64_t rows, uint64_t cols) {
            return encoder.stream(in, dest, rows, cols);
        });
    }, [&](std::ostream& out, const fs::path& model) {
        PinnedFile product(model);
        if (product.size_bytes() != plan.size_bytes()) throw std::runtime_error("incorrect model length");
        std::ostringstream json;
        json << R"({"profile":"qwen3-8b-base","encoder":"h64-beam4-q4","input_sha256":")" << expected_bf16
             << R"(","model_sha256":")" << product.sha256() << R"(","bytes":)" << product.size_bytes()
             << R"(,"gpu_uuid":")" << uuid << R"(","table_sha256":")" << expected_lut
             << R"(","ggml_base_sha256":")" << assets::ggml_base
             << R"(","h64_sha256":")" << assets::engine_h64_sha256
             << R"(","beam_sha256":")" << assets::trellis_encode_sha256
             << R"(","tensors":{"trellis2":102,"q4_0":6,"q8_0":146,"f32":145}})" << '\n';
        report = json.str();
        out << report;
    }, [&](const fs::path& model, const fs::path& manifest) {
        std::ifstream contents(model, std::ios::binary);
        plan.verify_header(contents);
        gguf::Model product(model, gguf::Profile::base);
        gguf::compare(source, product);
        validate_trellis(product);
        std::ifstream input(manifest, std::ios::binary);
        std::string read(report.size(), '\0');
        return input.read(read.data(), static_cast<std::streamsize>(read.size())) &&
               read == report && input.peek() == EOF && !input.bad();
    });
    std::cout << report;
}
}

int run_conversion(int argc, wchar_t** argv) {
    Options opts;
    try {
        opts = parse(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 2;
    }
    try {
        convert(opts);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "conversion failed: " << e.what() << '\n';
        return 1;
    }
}
