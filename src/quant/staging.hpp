#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <system_error>
#include <vector>

namespace quant_amd::staging {
using Path = std::filesystem::path;

[[noreturn]] inline void fail(const char* operation) {
    throw std::system_error(static_cast<int>(GetLastError()),std::system_category(),operation);
}

struct Handle {
    HANDLE value = INVALID_HANDLE_VALUE;
    Handle() = default;
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
    ~Handle() { reset(); }
    void reset() noexcept {
        if (value != INVALID_HANDLE_VALUE) CloseHandle(value);
        value = INVALID_HANDLE_VALUE;
    }
    void discard() noexcept {
        FILE_DISPOSITION_INFO info{TRUE};
        SetFileInformationByHandle(value,FileDispositionInfo,&info,sizeof info);
    }
};

// Lock the directory against renames and operate on that same object for both
// commit and rollback. Never enumerate stale siblings or recursively delete.
class Directory {
    Handle handle;
    bool published = false;
public:
    Path path;
    explicit Directory(const Path& target) {
        if (!target.has_filename() || target.filename() == "." || target.filename() == "..")
            throw std::invalid_argument("Invalid package directory");
        if (std::filesystem::exists(target)) throw std::runtime_error("Package already exists");
        std::random_device random;
        for (int attempt=0; attempt<16; ++attempt) {
            path = target.parent_path() / (L".quant-partial-" + std::to_wstring(random()) +
                                            L"-" + std::to_wstring(random()));
            if (!CreateDirectoryW(path.c_str(),nullptr)) {
                if (GetLastError() == ERROR_ALREADY_EXISTS) continue;
                fail("Create staging directory");
            }
            handle.value = CreateFileW(path.c_str(),DELETE | FILE_READ_ATTRIBUTES,
                FILE_SHARE_READ | FILE_SHARE_WRITE,nullptr,OPEN_EXISTING,
                FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,nullptr);
            if (handle.value == INVALID_HANDLE_VALUE) fail("Lock staging directory");
            BY_HANDLE_FILE_INFORMATION info{};
            if (!GetFileInformationByHandle(handle.value,&info)) fail("Inspect staging directory");
            if (!(info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ||
                (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT))
                throw std::runtime_error("Staging directory replaced");
            return;
        }
        throw std::runtime_error("Exclusive staging directory unavailable");
    }
    ~Directory() { if (!published) handle.discard(); }

    void publish(const Path& target, auto check_retry) {
        const auto bytes = target.native().size()*sizeof(wchar_t);
        if (bytes > 65534) throw std::invalid_argument("Package path too long");
        std::vector<std::byte> buffer(sizeof(FILE_RENAME_INFO)+bytes);
        auto info = reinterpret_cast<FILE_RENAME_INFO*>(buffer.data());
        info->ReplaceIfExists = FALSE;
        info->RootDirectory = nullptr;
        info->FileNameLength = static_cast<DWORD>(bytes);
        std::memcpy(info->FileName,target.c_str(),bytes);
        // A short-lived reader of a child can block a Windows directory rename.
        // Retry only the original no-replace operation on this same handle.
        for (DWORD delay=5;;delay*=2) {
            if (SetFileInformationByHandle(handle.value,FileRenameInfo,info,static_cast<DWORD>(buffer.size()))) {
                published = true;
                return;
            }
            const auto error = GetLastError();
            if ((error != ERROR_SHARING_VIOLATION && error != ERROR_ACCESS_DENIED) ||
                delay > 160 || GetFileAttributesW(target.c_str()) != INVALID_FILE_ATTRIBUTES ||
                GetLastError() != ERROR_FILE_NOT_FOUND)
                throw std::system_error(static_cast<int>(error),std::system_category(),
                                        "Publish package without replacement");
            Sleep(delay);
            check_retry();
        }
    }
};

class File {
    Handle lock;
    BY_HANDLE_FILE_INFORMATION id{};
    bool owned = false;
public:
    const Path path;
    explicit File(Path name) : path(std::move(name)) {
        lock.value = CreateFileW(path.c_str(),FILE_READ_ATTRIBUTES,FILE_SHARE_READ | FILE_SHARE_WRITE,
            nullptr,CREATE_NEW,FILE_ATTRIBUTE_NORMAL,nullptr);
        if (lock.value == INVALID_HANDLE_VALUE) fail("Create package file");
        if (!GetFileInformationByHandle(lock.value,&id)) fail("Inspect package file");
        owned = true;
    }
    void write(auto writer) {
        std::ofstream out;
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out.open(path,std::ios::binary);
        writer(static_cast<std::ostream&>(out));
        out.close();
        // The writer may have disabled stream exceptions.
        if (!out) throw std::runtime_error("Package write or close failed");
        // Exclude writers while the caller reopens the pair for validation.
        Handle reader;
        reader.value = CreateFileW(path.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,
                                   FILE_FLAG_OPEN_REPARSE_POINT,nullptr);
        if (reader.value == INVALID_HANDLE_VALUE) fail("Reopen package file for validation");
        LARGE_INTEGER size{};
        if (!GetFileSizeEx(reader.value,&size)) fail("Check package file size");
        if (!size.QuadPart) throw std::runtime_error("Empty package file");
        if (!GetFileInformationByHandle(reader.value,&id)) fail("Inspect closed package file");
        std::swap(lock.value,reader.value);
    }
    void check_unchanged() const {
        Handle reader;
        reader.value = CreateFileW(path.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,
                                   FILE_FLAG_OPEN_REPARSE_POINT,nullptr);
        BY_HANDLE_FILE_INFORMATION now{};
        if (reader.value == INVALID_HANDLE_VALUE || !GetFileInformationByHandle(reader.value,&now))
            fail("Recheck staged file before retry");
        if (now.dwVolumeSerialNumber != id.dwVolumeSerialNumber ||
            now.nFileIndexHigh != id.nFileIndexHigh || now.nFileIndexLow != id.nFileIndexLow ||
            now.nFileSizeHigh != id.nFileSizeHigh || now.nFileSizeLow != id.nFileSizeLow ||
            CompareFileTime(&now.ftLastWriteTime,&id.ftLastWriteTime) != 0)
            throw std::runtime_error("Staged file changed before rename retry");
    }
    void unlock() { lock.reset(); }
    void release() noexcept { owned = false; }

    ~File() {
        if (!owned) return;
        lock.reset();
        Handle candidate;
        candidate.value = CreateFileW(path.c_str(),DELETE | FILE_READ_ATTRIBUTES,FILE_SHARE_READ,
                                      nullptr,OPEN_EXISTING,FILE_FLAG_OPEN_REPARSE_POINT,nullptr);
        BY_HANDLE_FILE_INFORMATION current{};
        if (candidate.value != INVALID_HANDLE_VALUE && GetFileInformationByHandle(candidate.value,&current) &&
            current.dwVolumeSerialNumber == id.dwVolumeSerialNumber &&
            current.nFileIndexHigh == id.nFileIndexHigh && current.nFileIndexLow == id.nFileIndexLow)
            candidate.discard();
    }
};
} // namespace quant_amd::staging

namespace quant_amd {
// Callers write to borrowed streams, then reopen and validate both closed
// outputs. The parent must exist and be trusted. No recovery of orphaned work.
inline void publish_package(const staging::Path& destination, auto write_model,
                            auto write_report, auto validate) {
    if (destination.empty() || destination.native().find(L'\0') != staging::Path::string_type::npos)
        throw std::invalid_argument("Invalid package path");
    const auto target = std::filesystem::absolute(destination);
    staging::Directory stage(target);
    staging::File model_file(stage.path / "model.gguf");
    model_file.write(write_model);
    staging::File report_file(stage.path / "report.json");
    report_file.write([&](std::ostream& out) { write_report(out,model_file.path); });
    if (!validate(model_file.path,report_file.path)) throw std::runtime_error("Package validation failed");
    auto check_entries = [&] {
        bool has_model = false, has_report = false;
        for (const auto& entry : std::filesystem::directory_iterator(stage.path)) {
            if (entry.path() == model_file.path) has_model = true;
            else if (entry.path() == report_file.path) has_report = true;
            else throw std::runtime_error("Unexpected file in staged package");
        }
        if (!has_model || !has_report) throw std::runtime_error("Incomplete staged package");
    };
    check_entries();
    model_file.unlock();
    report_file.unlock();
    stage.publish(target,[&] {
        check_entries();
        model_file.check_unchanged();
        report_file.check_unchanged();
    });
    model_file.release();
    report_file.release();
}
} // namespace quant_amd
