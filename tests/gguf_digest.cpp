#include "quant/file_digest.hpp"
#include "quant/staging.hpp"
#include <fstream>
#include <iostream>

namespace fs = std::filesystem;
using quant_amd::PinnedFile;

static void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

static void rejected(const fs::path& path) {
    try { PinnedFile file(path); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("invalid pin accepted");
}

static void write(const fs::path& path, const std::string& data) {
    std::ofstream out(path,std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << data;
    out.close();
}

int main() try {
    auto root = fs::current_path() / (L"SHA test 漢字 ñ " + std::to_wstring(GetCurrentProcessId()) +
                                      L"-" + std::to_wstring(std::random_device{}()));
    require(fs::create_directory(root), "test directory exists");
    auto path = root / L"input á.gguf";
    auto other = root / "other";
    rejected(root);
    rejected(path);
    // Standard SHA-256 known-answer vectors, including a multi-buffer stream.
    write(path,"");
    require(PinnedFile(path).sha256() ==
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "empty digest");
    write(path,std::string(1000000,'a'));
    write(other,"replacement");
    {
        PinnedFile file(path);
        require(file.size_bytes() == 1000000, "wrong file size");
        const auto first = file.sha256();
        require(first == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
                && file.sha256() == first, "million-a digest");
        std::ifstream reader(path,std::ios::binary);
        require(reader.get() == 'a' && PinnedFile(path).sha256() == first, "second reader blocked");
        reader.close();
        HANDLE writer = CreateFileW(path.c_str(),GENERIC_WRITE,FILE_SHARE_READ | FILE_SHARE_WRITE,
                                    nullptr,OPEN_EXISTING,0,nullptr);
        if (writer != INVALID_HANDLE_VALUE) CloseHandle(writer);
        require(writer == INVALID_HANDLE_VALUE && GetLastError() == ERROR_SHARING_VIOLATION, "write allowed");
        require(!MoveFileExW(other.c_str(),path.c_str(),MOVEFILE_REPLACE_EXISTING), "replaced pinned file");
        require(!DeleteFileW(path.c_str()), "deleted pinned file");
    }
    require(MoveFileExW(other.c_str(),path.c_str(),MOVEFILE_REPLACE_EXISTING) != FALSE, "leaked pin");
    {
        std::ofstream writing(path);
        require(writing.is_open(), "cannot open writer");
        rejected(path);
    }
    const auto target = root / L"paquete final";
    constexpr auto abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    quant_amd::publish_package(target, [](auto& out) { out << "abc"; },
        [](auto& out, const fs::path& model) { out << PinnedFile(model).sha256(); },
        [&](const fs::path& model, const fs::path& report) {
            const PinnedFile file(model);
            std::ifstream second(model,std::ios::binary);
            std::string digest;
            std::ifstream(report) >> digest;
            return second.get() == 'a' && file.size_bytes() == 3 && file.sha256() == abc && digest == abc;
        });
    require(PinnedFile(target/"model.gguf").sha256() == abc, "published digest");
    fs::remove(target/"report.json");
    fs::remove(target/"model.gguf");
    fs::remove(target);
    fs::remove(path);
    fs::remove(root);
    std::cout << "SHA-256 vectors, read sharing, pin lifetime and staging passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
