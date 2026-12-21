#pragma once

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <istream>
#include <limits>
#include <memory>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

// The exported nano_vulkan session ABI. The implementation and ownership
// of mapped staging buffers remain in the session, including validation/teardown.
struct Session;
extern "C" {
const char* create_session(const char*, const uint64_t*, unsigned, Session**, void**, void**);
const char* dispatch_kernel(Session*, const char*, unsigned, unsigned, const uint32_t*, unsigned);
const char* transfer_buffer(Session*, unsigned, uint64_t, uint64_t, unsigned);
const char* flush_session(Session*);
void destroy_session(Session*);
}

namespace quant_amd {

// One session per conversion, single-threaded. Same tile and arena layout as
// qwen3_trellis.encode. Caller owns tensor eligibility, offsets and rollback.
class TrellisEncoder {
public:
    static constexpr float table[] = {
#include "trellis2-table.inc"
    };
    static_assert(sizeof(table)==4096*4 && std::numeric_limits<float>::is_iec559);
    static_assert(std::endian::native==std::endian::little);
private:
    static constexpr uint32_t base = 4096;
    static constexpr uint32_t capacity = 4u << 20;
    std::unique_ptr<Session, decltype(&destroy_session)> session{nullptr, destroy_session};
    void* upload = nullptr;
    void* download = nullptr;
    std::vector<uint16_t> bf16;
    std::vector<char> packed;

    static void check(const char* error) {
        if (error) throw std::runtime_error(error);
    }

    void tile(std::istream& source, std::ostream& output, uint32_t rows, uint32_t cols) {
        const uint32_t elements = rows*cols;
        const uint32_t blocks = elements/64;
        bf16.resize(elements);
        if (!source.read(reinterpret_cast<char*>(bf16.data()), 2ll*elements))
            throw std::runtime_error("truncated BF16 Trellis2 input");
        auto* bytes = static_cast<char*>(upload);
        for (uint32_t j=0; j<elements; ++j) {
            if ((bf16[j] & 0x7fffu) >= 0x7f80u)
                throw std::domain_error("nonfinite BF16 Trellis2 input");
            const uint32_t bits = static_cast<uint32_t>(bf16[j]) << 16;
            std::memcpy(bytes+4*j, &bits, sizeof(bits));
        }
        check(transfer_buffer(session.get(),0,4*base,4ull*elements,0));
        const uint32_t rotate[]{base,base+elements,cols};
        check(dispatch_kernel(session.get(),"engine_h64",cols/64,rows,rotate,3));
        const uint32_t beam[]{base+elements,base,0,blocks,0};
        check(dispatch_kernel(session.get(),"trellis_encode",(blocks+63)/64,1,beam,5));
        check(transfer_buffer(session.get(),0,4*base,20ull*blocks,1));

        const auto* raw = static_cast<const char*>(download);
        packed.resize(18ull*blocks);
        for (uint32_t b=0; b<blocks; ++b) {
            uint32_t scale;
            std::memcpy(&scale,raw+20*b,4);
            // The high half is zero for a shader write. An untouched BF16
            // input word has zero low half and cannot pass this check either.
            if (!scale || scale>=0x7c00u)
                throw std::domain_error("invalid Trellis2 scale at block " + std::to_string(b));
            std::memcpy(packed.data()+18*b,raw+20*b,2);
            std::memcpy(packed.data()+18*b+2,raw+20*b+4,16);
        }
        if (!output.write(packed.data(),static_cast<std::streamsize>(packed.size())))
            throw std::runtime_error("Trellis2 FFN write error");
    }

public:
    explicit TrellisEncoder(const std::string& selector) {
        if (selector.size()!=37 || !selector.starts_with("uuid:") ||
            selector.find_first_not_of("0123456789abcdefABCDEF",5)!=std::string::npos)
            throw std::invalid_argument("expected explicit GPU uuid:<32 hex digits>");
        const uint64_t arena = 48ull << 20;
        Session* raw = nullptr;
        check(create_session(selector.c_str(),&arena,1,&raw,&upload,&download));
        session.reset(raw);
        if (!session || !upload || !download)
            throw std::runtime_error("incomplete Vulkan session");
        std::memcpy(upload,table,sizeof(table));
        check(transfer_buffer(session.get(),0,0,sizeof(table),0));
        check(flush_session(session.get()));
    }
    TrellisEncoder(const TrellisEncoder&) = delete;
    TrellisEncoder& operator=(const TrellisEncoder&) = delete;

    uint64_t stream(std::istream& source, std::ostream& output, uint64_t rows, uint64_t cols) {
        if (!rows || !((cols==4096 && rows<=12288) || (cols==12288 && rows<=4096)))
            throw std::invalid_argument("expected complete Qwen3-8B BF16 FFN rows");
        const auto width = static_cast<uint32_t>(cols);
        const uint32_t step = capacity/width;
        for (uint64_t row=0; row<rows; row+=step) {
            const auto count = (std::min<uint64_t>)(rows-row, step);
            tile(source,output,static_cast<uint32_t>(count),width);
        }
        return rows*(cols/64)*18;
    }
};

} // namespace quant_amd
