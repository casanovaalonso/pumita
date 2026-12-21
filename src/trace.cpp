#include "moe.hpp"
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>

namespace moe {
// Capture only the values actually produced by the device. The T1
// verifier binds them to a sample and pinned source before publication.
void exportTrace(const BlockResult& r, const Path& directory) {
    if (r.routing.coefficients.size() != 10 || r.logits.size() != 512 ||
        r.latent.size() != 768 || r.mixture.size() != 768 || r.normed.size() != 768 ||
        r.experts.w1.size() != 40960 || r.experts.activation.size() != 40960 ||
        r.experts.w2.size() != 7680 || r.sharedW1.size() != 4096 ||
        r.sharedActivation.size() != 4096 || r.routed.size() != 3072 ||
        r.shared.size() != 3072 || r.sum.size() != 3072 ||
        r.shortcut.size() != 3072 || r.sharedInput.size() != 3072)
        throw std::invalid_argument("Invalid capture shape");
    if (!std::filesystem::create_directory(directory))
        throw std::runtime_error("Trace directory must be new");
    auto save = [&](const char* name, std::span<const uint32_t> words) {
        std::ofstream out;
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.open(directory / name, std::ios::binary);
        out.write(reinterpret_cast<const char*>(words.data()), words.size_bytes());
        out.close();
    };
    save("shortcut", r.shortcut);
    save("shared_input", r.sharedInput);
    save("ids", r.routing.ids);
    save("g", r.routing.coefficients);
    save("logits", r.logits);
    save("z", r.latent);
    save("w1", r.experts.w1);
    save("activation", r.experts.activation);
    save("w2", r.experts.w2);
    save("mixture", r.mixture);
    save("normed", r.normed);
    save("routed", r.routed);
    save("sharedW1", r.sharedW1);
    save("sharedActivation", r.sharedActivation);
    save("shared", r.shared);
    save("sum", r.sum);
    std::ofstream meta;
    meta.exceptions(std::ios::badbit | std::ios::failbit);
    meta.imbue(std::locale::classic());
    meta.open(directory / "capture.tmp");
    meta << std::setprecision(std::numeric_limits<float>::max_digits10)
         << "{\"precision\":\"" << (r.bf16 ? "bf16" : "fp32")
         << "\",\"margin\":" << r.routing.margin << "}\n";
    meta.close();
    std::filesystem::rename(directory / "capture.tmp", directory / "capture.json");
}
}
