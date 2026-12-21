#include "device.hpp"

#include <exception>
#include <iomanip>
#include <iostream>

namespace {
void quotedString(std::string_view s) {
    std::cout << '"';
    for (unsigned char c : s) {
        if (c < 32)
            std::cout << "\\u00" << std::hex << std::setfill('0') << std::setw(2) << unsigned(c) << std::dec;
        else {
            if (c == '"' || c == '\\') std::cout << '\\';
            std::cout << c;
        }
    }
    std::cout << '"';
}

void optionalString(std::string_view s) {
    if (s.empty()) std::cout << "null";
    else quotedString(s);
}

void printInventory(const std::vector<quant_amd::Adapter>& devices) {
    std::cout << std::boolalpha << R"({"devices":[)";
    for (size_t i = 0; i < devices.size(); ++i) {
        const auto& d = devices[i];
        if (i) std::cout << ',';
        std::cout << R"({"index":)" << i << R"(,"name":)";
        quotedString(d.name);
        std::cout << R"(,"discrete":)" << d.discrete << R"(,"uuid":)";
        optionalString(d.uuid);
        std::cout << R"(,"luid":)";
        optionalString(d.luid);
        std::cout << R"(,"pci":)";
        optionalString(d.pci);
        std::cout << R"(,"driver":)";
        quotedString(d.driver);
        std::cout << R"(,"extensions":[)";
        for (size_t j = 0; j < d.extensions.size(); ++j) {
            if (j) std::cout << ',';
            quotedString(d.extensions[j]);
        }
        std::cout << R"(],"budget_bytes":)" << (d.budget ? std::to_string(*d.budget) : "null")
                  << R"(,"compute":)" << bool(d.timestampBits)
                  << R"(,"api":")" << d.apiString() << '"'
                  << R"(,"limits":{"invocations":)" << d.invocations
                  << R"(,"shared_bytes":)" << d.shared << R"(,"group_size_x":)" << d.groupX
                  << R"(,"storage_range":)" << d.range << R"(,"storage_per_stage":)" << d.stage
                  << R"(,"storage_per_set":)" << d.set << R"(,"push_bytes":)" << d.push
                  << R"(},"timeline":)" << d.timeline << R"(,"host_query_reset":)" << d.hostReset
                  << R"(,"dynamic_indexing":)" << d.dynamic << R"(,"streaming":)" << d.ready(true, true)
                  << R"(,"shaders":{)";
        bool first = true;
        for (auto s : quant_amd::shaders) {
            if (!first) std::cout << ',';
            first = false;
            quotedString(s.name);
            std::cout << R"(:{"invocations":)" << s.invocations << R"(,"shared_bytes":)" << s.shared
                      << R"(,"supported":)" << d.supports(s) << '}';
        }
        std::cout << "}}";
    }
    std::cout << "]}\n";
}
} // namespace

#ifdef QUANT_EMBED_ENCODER
int run_conversion(int argc, wchar_t** argv);
int wmain(int argc, wchar_t** argv) {
    if (argc > 1 && std::wstring_view(argv[1]) == L"convert") return run_conversion(argc, argv);
    if (argc != 3 || std::wstring_view(argv[1]) != L"doctor" || std::wstring_view(argv[2]) != L"--json") {
#else
int main(int argc, char** argv) {
    if (argc != 3 || std::string_view(argv[1]) != "doctor" || std::string_view(argv[2]) != "--json") {
#endif
        std::cerr << "usage: quant-amd doctor --json\n";
        return 2;
    }
    try {
        printInventory(quant_amd::inventory());
        return std::cout ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "Vulkan inventory: " << e.what() << '\n';
        return 1;
    }
}
