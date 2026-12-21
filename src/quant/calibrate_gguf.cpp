// Capture the inputs to FFN projections for empirical second moments.
#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <regex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
struct Projection {
    size_t width = 0;
    uint64_t count = 0;
    std::vector<float> input;
    std::ofstream out;

    void add(const ggml_tensor* tensor, size_t offset) {
        ggml_backend_tensor_get(tensor, input.data(), offset, width * sizeof(float));
        if (!std::all_of(input.begin(), input.end(), [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("nonfinite projection input");
        out.write(reinterpret_cast<const char*>(input.data()), width * sizeof(float));
        if (!out) throw std::runtime_error("cannot write projection activations");
        ++count;
    }

    void finish(const std::filesystem::path& dir, const std::string& name) {
        if (!count) throw std::runtime_error("no activations for " + name);
        out.close();
        if (!out) throw std::runtime_error("cannot finish capture for " + name);
        std::ofstream count_file(dir / (name + ".count"));
        count_file << count << ' ' << width << '\n';
        count_file.close();
        if (!count_file) throw std::runtime_error("cannot write sample count for " + name);
    }
};

struct Capture {
    std::filesystem::path output;
    std::map<std::string, Projection, std::less<>> projections;
    std::string error;
};

bool observe(ggml_tensor* tensor, bool ask, void* opaque) {
    auto& capture = *static_cast<Capture*>(opaque);
    const bool routed = tensor->op == GGML_OP_MUL_MAT_ID;
    if (!routed && tensor->op != GGML_OP_MUL_MAT) return false;
    const auto* weight = tensor->src[0];
    if (!weight) return false;
    const auto it = capture.projections.find(ggml_get_name(weight));
    if (it == capture.projections.end()) return false;
    if (ask) return true;
    try {
        const auto* x = tensor->src[1];
        if (!x || x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) ||
            x->ne[0] <= 0 || weight->ne[0] != x->ne[0] ||
            x->ne[3] != 1 || (!routed && x->ne[2] != 1))
            throw std::runtime_error("unsupported projection input layout");
        auto& projection = it->second;
        const auto width = static_cast<size_t>(x->ne[0]);
        if (!projection.width) {
            projection.width = width;
            projection.input.resize(width);
            projection.out.open(capture.output / (it->first + ".f32"), std::ios::binary);
        }
        if (projection.width != width)
            throw std::runtime_error("projection input width changed");
        if (routed) {
            const auto* ids = tensor->src[2];
            if (!ids || ids->ne[0] <= 0 || ids->ne[1] != x->ne[2] ||
                x->ne[1] <= 0 || ids->ne[0] % x->ne[1])
                throw std::runtime_error("unsupported expert routing layout");
            // Every routed assignment contributes once. All routed experts
            // within this projection share the resulting second moment.
            for (int64_t token = 0; token < x->ne[2]; ++token) {
                for (int64_t slot = 0; slot < ids->ne[0]; ++slot)
                    projection.add(x, token * x->nb[2] + (slot % x->ne[1]) * x->nb[1]);
            }
        } else {
            for (int64_t token = 0; token < x->ne[1]; ++token)
                projection.add(x, token * x->nb[1]);
        }
        return true;
    } catch (const std::exception& e) {
        capture.error = it->first + ": " + e.what();
        return false;
    }
}

void trim_cr(std::string& line) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
}

void calibrate(const std::filesystem::path& model_path, const std::filesystem::path& corpus_path,
               const std::filesystem::path& output, const std::filesystem::path& names_path,
               int max_tokens) {
    Capture capture{output, {}, {}};
    std::ifstream names(names_path);
    const std::regex projection_name(R"(blk\.[0-9]+\.ffn_(gate_up|gate|up|down)(_exps|_shexp)?\.weight)");
    for (std::string name; std::getline(names, name);) {
        trim_cr(name);
        if (!std::regex_match(name, projection_name) || !capture.projections.try_emplace(name).second)
            throw std::runtime_error("invalid or duplicate projection name: " + name);
    }
    if (!names.eof() || capture.projections.empty())
        throw std::runtime_error("cannot read projection names");
    std::ifstream corpus(corpus_path, std::ios::binary);
    if (!corpus) throw std::runtime_error("cannot open calibration corpus");
    if (!std::filesystem::is_directory(output) || !std::filesystem::is_empty(output))
        throw std::runtime_error("calibration output must be an empty directory");

    auto mp = llama_model_default_params();
    ggml_backend_dev_t cpu_only[] = {nullptr};
    mp.devices = cpu_only;
    mp.n_gpu_layers = 0;
    const auto model_utf8 = model_path.u8string();
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(reinterpret_cast<const char*>(model_utf8.c_str()), mp),
        llama_model_free);
    if (!model) throw std::runtime_error("cannot load calibration model");
    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = static_cast<uint32_t>(max_tokens);
    cp.n_ubatch = (std::min)(cp.n_batch, 128u);
    cp.offload_kqv = false;
    cp.op_offload = false;
    cp.cb_eval = observe;
    cp.cb_eval_user_data = &capture;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), cp), llama_free);
    if (!ctx) throw std::runtime_error("cannot initialize calibration context");
    const auto* vocab = llama_model_get_vocab(model.get());
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    if (!batch) throw std::runtime_error("cannot initialize calibration batch");
    size_t total = 0;
    for (std::string line; std::getline(corpus, line);) {
        trim_cr(line);
        if (line.find_first_not_of(" \t") == std::string::npos) continue;
        if (line.size() > 1024 * 1024) throw std::runtime_error("calibration line exceeds 1 MiB");
        std::vector<llama_token> ids(line.size() + 2);
        const auto text_size = static_cast<int32_t>(line.size());
        auto tokenize = [&] {
            return llama_tokenize(vocab, line.data(), text_size,
                                  ids.data(), static_cast<int32_t>(ids.size()), true, false);
        };
        auto n = tokenize();
        if (n < 0 && n >= -8 * 1024 * 1024) {
            ids.resize(-n);
            n = tokenize();
        }
        if (n <= 0) throw std::runtime_error("cannot tokenize calibration input");
        const auto count = (std::min)(n, max_tokens);
        llama_batch_ext_clear(batch.get());
        // Request every output so graph pruning does not drop final-layer
        // projection inputs for earlier tokens in the batch.
        for (llama_pos position = 0; position < count; ++position) {
            const auto idx = llama_batch_ext_add_token(batch.get(), 0, ids[position]);
            if (idx < 0 || !llama_batch_ext_set_pos(batch.get(), idx, &position) ||
                !llama_batch_ext_set_output_logits(batch.get(), idx, true))
                throw std::runtime_error("cannot populate calibration batch");
        }
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        const auto status = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
        llama_synchronize(ctx.get());
        if (!capture.error.empty()) throw std::runtime_error(capture.error);
        if (status) throw std::runtime_error("llama_process failed during calibration");
        total += count;
    }
    if (!corpus.eof() || !total) throw std::runtime_error("cannot read calibration samples");
    for (auto& [name, projection] : capture.projections) projection.finish(output, name);
    std::cerr << "Calibrated " << capture.projections.size() << " projections on " << total << " tokens\n";
}
} // namespace

int wmain(int argc, wchar_t** argv) {
    static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
    if (argc != 5 && argc != 6) {
        std::cerr << "usage: quant-amd-calibrate MODEL.gguf CORPUS.txt OUTPUT_DIR TENSOR_LIST.txt [tokens_per_line]\n";
        return 2;
    }
    try {
        size_t used = 0;
        const int limit = argc == 6 ? std::stoi(argv[5], &used) : 256;
        if (limit < 1 || limit > 4096 || (argc == 6 && argv[5][used]))
            throw std::runtime_error("tokens_per_line must be between 1 and 4096");
        llama_log_set([](ggml_log_level level, const char* text, void*) {
            if (level >= GGML_LOG_LEVEL_WARN && level <= GGML_LOG_LEVEL_ERROR)
                std::cerr << text;
        }, nullptr);
        llama_backend_init();
        calibrate(argv[1], argv[2], argv[3], argv[4], limit);
        llama_backend_free();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "gguf calibration: " << e.what() << '\n';
        return 1;
    }
}
