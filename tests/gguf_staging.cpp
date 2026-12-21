#define NOMINMAX
#include <windows.h>
#include <filesystem>

// This translation unit alone injects failures at the Windows rename boundary.
// All successful renames and all rollback operations use the real API.
static thread_local struct RenameFault {
    DWORD error{};
    unsigned failures{}, calls{};
    std::filesystem::path competitor{}, unexpected{}, changed{};
} fault;

static BOOL test_set_info(HANDLE h, FILE_INFO_BY_HANDLE_CLASS kind, void* data, DWORD size) {
    if (kind == FileRenameInfo && fault.error && ++fault.calls <= fault.failures) {
        if (!fault.competitor.empty()) std::filesystem::create_directory(fault.competitor);
        if (!fault.unexpected.empty()) std::filesystem::create_directory(fault.unexpected);
        if (!fault.changed.empty() && !DeleteFileW(fault.changed.c_str()))
            throw std::runtime_error("cannot remove staged test file");
        if (!fault.changed.empty()) {
            auto replacement = CreateFileW(fault.changed.c_str(),GENERIC_WRITE,0,nullptr,CREATE_NEW,0,nullptr);
            if (replacement == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot replace staged test file");
            CloseHandle(replacement);
        }
        SetLastError(fault.error);
        return FALSE;
    }
    return SetFileInformationByHandle(h,kind,data,size);
}
#define SetFileInformationByHandle test_set_info
#include "quant/staging.hpp"
#undef SetFileInformationByHandle
#include <fstream>
#include <iostream>
#include <process.h>
#include <thread>

namespace fs = std::filesystem;
using quant_amd::publish_package;

static void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

static std::string read(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    require(in.is_open(), "missing fixture");
    return {std::istreambuf_iterator<char>(in), {}};
}

static auto model = [](std::ostream& out) { out << "header123"; };
static auto report = [](std::ostream& out, const fs::path& path) { out << read(path); };
static auto valid = [](const fs::path& m, const fs::path& r) {
    return read(m) == "header123" && read(r) == "header123";
};

static void reject(auto action) {
    try { action(); }
    catch (const std::exception& e) {
        require(*e.what() != '\0', "empty diagnostic");
        return;
    }
    throw std::runtime_error("expected rejection");
}

static void test_interrupted_export(const fs::path& target) {
    constexpr int tensors = 399;
    const auto expected = "header" + std::string(tensors,'x');
    for (int stop = 0; stop < tensors+3; ++stop) {
        int step = 0;
        auto checkpoint = [&] {
            if (step++ == stop) throw std::runtime_error("interrupted");
        };
        reject([&] {
            publish_package(target, [&](std::ostream& out) {
                out << "header";
                checkpoint();
                for (int tensor = 1; tensor <= tensors; ++tensor) {
                    out << 'x';
                    checkpoint();
                }
            }, [&](std::ostream& out, const fs::path& m) {
                checkpoint();
                report(out,m);
            }, [&](const fs::path& m, const fs::path& r) {
                require(read(m) == expected && read(r) == expected, "bad files before rename");
                checkpoint();
                return true;
            });
        });
        require(step == stop+1 && !fs::exists(target), "wrong interruption point");
    }
}

static void test_rename(const fs::path& target) {
    for (DWORD error : {ERROR_ACCESS_DENIED, ERROR_SHARING_VIOLATION}) {
        fault = {error, 2};
        publish_package(target,model,report,valid);
        require(fault.calls >= 3 && valid(target/"model.gguf",target/"report.json"), "retry failed");
        fs::remove(target/"model.gguf");
        fs::remove(target/"report.json");
        fs::remove(target);
    }
    fault = {ERROR_SHARING_VIOLATION, 100};
    reject([&] { publish_package(target,model,report,valid); });
    require(fault.calls == 7 && !fs::exists(target), "unbounded retry");
    fault = {ERROR_DISK_FULL, 1};
    reject([&] { publish_package(target,model,report,valid); });
    require(fault.calls == 1 && !fs::exists(target), "retried permanent error");
    fault = {ERROR_ACCESS_DENIED, 1, 0, target};
    reject([&] { publish_package(target,model,report,valid); });
    require(fault.calls == 1 && fs::is_empty(target), "retried over competitor");
    fs::remove(target);
    fault = {ERROR_SHARING_VIOLATION, 1};
    reject([&] {
        publish_package(target,model,report,[&](auto& m,auto& r) {
            fault.unexpected = m.parent_path() / "unknown";
            return valid(m,r);
        });
    });
    require(fault.calls == 1 && !fs::exists(target) && fs::is_directory(fault.unexpected),
            "published or removed unexpected entry during retry");
    fs::remove(fault.unexpected);
    fs::remove(fault.unexpected.parent_path());
    fault = {ERROR_ACCESS_DENIED, 1};
    reject([&] {
        publish_package(target,model,report,[&](auto& m,auto& r) {
            fault.changed = r;
            return valid(m,r);
        });
    });
    require(fault.calls == 1 && !fs::exists(target) && fs::file_size(fault.changed) == 0,
            "published or removed replacement during retry");
    fs::remove(fault.changed);
    fs::remove(fault.changed.parent_path());
    fault = {};
}

int wmain(int argc, wchar_t** argv) try {
    if (argc == 2) {
        publish_package(argv[1], model, [](std::ostream&, const fs::path&) {
            std::_Exit(17); // no destructors
        }, valid);
        return 2;
    }
    auto root = fs::current_path() / (L"Test 漢字 á " + std::to_wstring(GetCurrentProcessId()) +
                                      L"-" + std::to_wstring(std::random_device{}()));
    require(fs::create_directory(root), "test root exists");
    const auto target = root / L"model ñ";
    const auto source = root / "source.gguf";
    std::ofstream(source) << "untouched";
    test_rename(target);
    test_interrupted_export(target);
    reject([&] { publish_package(target, model, report, [](auto&,auto&) { return false; }); });
    reject([&] { publish_package(target, model, [](auto&,auto&) {}, valid); });
    reject([&] { publish_package(target, [](auto& out) { out.setstate(std::ios::badbit); }, report, valid); });
    auto silent_error = [](std::ostream& out) {
        out.exceptions(std::ios::goodbit);
        out << "partial";
        out.setstate(std::ios::badbit);
    };
    bool validated = false;
    auto unexpected = [&](auto&,auto&) { validated = true; return false; };
    reject([&] { publish_package(target, silent_error, report, unexpected); });
    reject([&] { publish_package(target, model, [&](auto& out,auto&) { silent_error(out); }, unexpected); });
    require(!validated, "silent stream error reached validation");
    reject([&] { publish_package(target, [](auto&) {}, report, unexpected); });
    reject([&] { publish_package(target, model, [](auto&,auto&) {}, unexpected); });
    require(!validated, "empty package file reached validation");
    reject([&] { publish_package(source / "invalid", model, report, valid); });
    reject([&] { publish_package(source, model, report, valid); });
    require(!fs::exists(target) && std::distance(fs::directory_iterator(root),{}) == 1, "failed cleanup");

    bool denied = false;
    reject([&] {
        publish_package(target, model, report, [&](const fs::path& m, const fs::path&) {
            HANDLE attempt = CreateFileW(m.c_str(),GENERIC_WRITE,FILE_SHARE_READ | FILE_SHARE_WRITE,
                                          nullptr,OPEN_EXISTING,0,nullptr);
            if (attempt != INVALID_HANDLE_VALUE) CloseHandle(attempt);
            else denied = GetLastError() == ERROR_SHARING_VIOLATION;
            return false;
        });
    });
    require(denied && !fs::exists(target), "file writable during validation");

    fs::path foreign;
    reject([&] {
        publish_package(target, model, report, [&](const fs::path& m, const fs::path&) {
            foreign = m.parent_path() / "unknown";
            std::ofstream(foreign) << "foreign";
            return true;
        });
    });
    require(!fs::exists(target) && read(foreign) == "foreign", "foreign file published or removed");
    fs::remove(foreign);
    require(fs::remove(foreign.parent_path()), "own staged files left behind");

    bool occupied = false;
    reject([&] {
        publish_package(target, model, report, [&](auto&,auto&) {
            occupied = fs::create_directory(target);
            return true;
        });
    });
    require(occupied && fs::is_empty(target), "replaced empty destination");
    fs::remove(target);

    auto exe = fs::absolute(argv[0]);
    std::wstring arg = L"\"" + target.wstring() + L"\"";
    require(_wspawnl(_P_WAIT,exe.c_str(),L"child",arg.c_str(),nullptr) == 17, "crash fixture");
    require(!fs::exists(target), "published interrupted export");
    fs::path orphan;
    for (const auto& entry : fs::directory_iterator(root))
        if (entry.is_directory()) orphan = entry.path();
    require(!orphan.empty() && read(orphan/"model.gguf") == "header123", "lost interrupted model");

    // Force the other writer to win after our validation, before our rename.
    bool raced = false;
    reject([&] {
        publish_package(target, model, report, [&](const fs::path& m, const fs::path& r) {
            if (!valid(m,r)) return false;
            std::exception_ptr failure;
            std::thread other([&] {
                try {
                    publish_package(target, [](auto& out) { out << "winner"; }, report,
                        [](auto& a,auto& b) { return read(a) == "winner" && read(b) == "winner"; });
                } catch (...) { failure = std::current_exception(); }
            });
            other.join();
            if (failure) std::rethrow_exception(failure);
            raced = true;
            return true;
        });
    });
    require(raced, "competing writer failed");
    reject([&] { publish_package(target, model, report, valid); });
    require(read(target/"model.gguf") == "winner" && read(target/"report.json") == "winner", "clobbered result");
    require(read(source) == "untouched" && read(orphan/"model.gguf") == "header123", "foreign change");

    for (const auto& dir : {target,orphan}) {
        fs::remove(dir/"model.gguf");
        fs::remove(dir/"report.json");
        require(fs::remove(dir), "test directory not empty");
    }
    fs::remove(source);
    require(fs::remove(root), "unclaimed staging directory");
    std::cout << "staging checks passed (399 tensors, 402 interruptions, rename retries)\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
