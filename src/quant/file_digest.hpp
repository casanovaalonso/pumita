#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <bcrypt.h>
#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <system_error>
#include <vector>

namespace quant_amd {

// Keep a read-only Windows handle alive while downstream readers reopen the
// same regular file. The caller must control the parent path and its ancestors.
class PinnedFile {
    std::unique_ptr<void,decltype(&CloseHandle)> file_{nullptr,CloseHandle};
    std::uint64_t size_ = 0;
    mutable std::once_flag hashed_;
    mutable std::string digest_;

    [[noreturn]] static void file_error(const char* operation) {
        throw std::system_error(static_cast<int>(GetLastError()),std::system_category(),operation);
    }

    std::string compute() const {
        BCRYPT_HASH_HANDLE raw = nullptr;
        if (!BCRYPT_SUCCESS(BCryptCreateHash(BCRYPT_SHA256_ALG_HANDLE,&raw,nullptr,0,nullptr,0,0)))
            throw std::runtime_error("BCryptCreateHash SHA-256 failed");
        std::unique_ptr<void,decltype(&BCryptDestroyHash)> hash(raw,BCryptDestroyHash);
        if (!SetFilePointerEx(file_.get(),{},nullptr,FILE_BEGIN)) file_error("Seek pinned input");
        std::vector<UCHAR> block(256*1024);
        std::uint64_t total = 0;
        for (;;) {
            DWORD count = 0;
            if (!ReadFile(file_.get(),block.data(),static_cast<DWORD>(block.size()),&count,nullptr))
                file_error("Read pinned input");
            if (!count) break;
            total += count;
            if (!BCRYPT_SUCCESS(BCryptHashData(hash.get(),block.data(),count,0)))
                throw std::runtime_error("BCryptHashData SHA-256 failed");
        }
        if (total != size_) throw std::runtime_error("Pinned input size changed");
        std::array<UCHAR,32> bytes{};
        if (!BCRYPT_SUCCESS(BCryptFinishHash(hash.get(),bytes.data(),static_cast<ULONG>(bytes.size()),0)))
            throw std::runtime_error("BCryptFinishHash SHA-256 failed");
        constexpr char hex[] = "0123456789abcdef";
        std::string result;
        result.reserve(64);
        for (auto byte : bytes) {
            result += hex[byte >> 4];
            result += hex[byte & 15];
        }
        return result;
    }

public:
    explicit PinnedFile(const std::filesystem::path& path) {
        if (path.empty() || path.native().find(L'\0') != std::wstring::npos)
            throw std::invalid_argument("Invalid pinned input path");
        HANDLE raw = CreateFileW(path.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,
                                 FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_SEQUENTIAL_SCAN,nullptr);
        if (raw == INVALID_HANDLE_VALUE) file_error("Open pinned input");
        file_.reset(raw);
        if (GetFileType(raw) != FILE_TYPE_DISK) throw std::runtime_error("Expected a disk file");
        BY_HANDLE_FILE_INFORMATION info{};
        if (!GetFileInformationByHandle(raw,&info)) file_error("Inspect pinned input");
        if (info.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT))
            throw std::runtime_error("Expected a regular file");
        size_ = (std::uint64_t(info.nFileSizeHigh) << 32) | info.nFileSizeLow;
    }

    std::uint64_t size_bytes() const noexcept { return size_; }

    std::string sha256() const {
        std::call_once(hashed_,[this] { digest_ = compute(); });
        return digest_;
    }
};
} // namespace quant_amd
