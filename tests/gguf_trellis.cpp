#include "quant/trellis_stream.hpp"

#include <iostream>
#include <sstream>
#include <string_view>

namespace {
void require(bool ok) {
    if (!ok) throw std::runtime_error("Trellis2 test failed");
}

template<class F>
void rejects(F fn, std::string_view message) {
    try { fn(); }
    catch (const std::exception& e) {
        if (std::string_view(e.what()).find(message) != std::string_view::npos) return;
        throw;
    }
    throw std::runtime_error("Expected failure: " + std::string(message));
}

std::string fixture(unsigned rows, unsigned width) {
    std::string bytes;
    bytes.reserve(2ull*rows*width);
    for (unsigned i = 0; i < rows*width; ++i) {
        float value = (static_cast<int>(i*73%251)-125)/128.f;
        auto bits = static_cast<uint16_t>(std::bit_cast<uint32_t>(value)>>16);
        bytes.append(reinterpret_cast<const char*>(&bits), sizeof(bits));
    }
    return bytes;
}
}

#ifdef QUANT_TRELLIS_MOCK
namespace {
constexpr auto gpu = "uuid:00000000030000000000000000000000";
unsigned opened{}, closed{}, tiles{}, cols{}, count{};
uint32_t scale = 0x3c00;
std::string failure;
struct Buffers {
    std::vector<uint32_t> up = std::vector<uint32_t>(4u << 20);
    std::vector<uint32_t> down = std::vector<uint32_t>(65536*5);
};
}
struct Session : Buffers {};
extern "C" const char* create_session(const char* selector, const uint64_t* sizes, unsigned banks,
                                      Session** s, void** up, void** down) {
    require(std::string_view(selector)==gpu && banks==1 && sizes[0]==(48ull<<20));
    if (failure=="create") return "create failure";
    *s = new Session;
    *up = (*s)->up.data();
    *down = (*s)->down.data();
    ++opened;
    return nullptr;
}
extern "C" void destroy_session(Session* s) { ++closed; delete s; }
extern "C" const char* flush_session(Session*) {
    return failure=="flush" ? "flush failure" : nullptr;
}
extern "C" const char* transfer_buffer(Session* s, unsigned bank, uint64_t offset,
                                      uint64_t bytes, unsigned read) {
    require(bank==0);
    if (!offset) {
        require(!read && bytes==16384 && s->up[0]==std::bit_cast<uint32_t>(-3.962295055e-01f));
    } else {
        require(offset==16384);
        if (!read) {
            require(bytes>0 && bytes<=(16ull<<20) && bytes%256==0);
            count = static_cast<unsigned>(bytes/256);
            for (unsigned j = 0; j < count*64; ++j) {
                unsigned i = tiles*(4194304/cols)*cols+j;
                float expected = (static_cast<int>(i*73%251)-125)/128.f;
                require(s->up[j]==std::bit_cast<uint32_t>(expected));
            }
        } else {
            require(bytes==20ull*count);
            ++tiles;
            if (failure=="read") return "read failure";
        }
    }
    return nullptr;
}
extern "C" const char* dispatch_kernel(Session* s, const char* shader, unsigned x, unsigned y,
                                      const uint32_t* p, unsigned n) {
    if (std::string_view(shader)=="engine_h64") {
        require(n==3 && p[0]==4096 && p[1]==4096+count*64 && p[2]==cols);
        require(x==cols/64 && x*y==count);
    } else {
        require(std::string_view(shader)=="trellis_encode" && n==5);
        require(x==(count+63)/64 && y==1 && p[0]==4096+count*64 && p[1]==4096);
        require(!p[2] && p[3]==count && !p[4]);
        for (unsigned j=0; j<count; ++j) {
            s->down[5*j] = j+1==count ? scale : 0x3c00;
            for (unsigned k=1; k<=4; ++k)
                s->down[5*j+k] = 0x01010101u*(k+tiles);
        }
    }
    return failure=="dispatch" ? "dispatch failure" : nullptr;
}

static void test_mock() {
    using quant_amd::TrellisEncoder;
    for (auto bad : {"", "auto", "uuid:012", "uuid:zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz"})
        rejects([&]{ TrellisEncoder encoder(bad); }, "uuid");
    require(opened==0);
    for (auto error : {"create","flush","dispatch","read"}) {
        failure=error;
        tiles=0;
        cols=4096;
        std::istringstream input(fixture(1,cols));
        std::ostringstream out;
        rejects([&]{
            TrellisEncoder encoder(gpu);
            encoder.stream(input,out,1,cols);
        }, error);
        require(opened==closed && out.str().empty());
    }
    failure.clear();
    {
        TrellisEncoder encoder(gpu);
        auto before = opened;
        for (unsigned width : {4096u,12288u}) {
            cols=width;
            tiles=0;
            auto rows = 4194304/cols+1;
            std::istringstream input(fixture(rows,cols)+"!");
            std::ostringstream out;
            auto bytes = encoder.stream(input,out,rows,cols);
            require(bytes==18ull*rows*(cols/64) && input.get()=='!' && tiles==2);
            auto data = out.str();
            require(data.size()==bytes);
            for (size_t j=0; j<bytes; j+=18) {
                require(data[j]==0 && data[j+1]==60);
                for (unsigned k=0; k<16; ++k)
                    require(data[j+2+k]==static_cast<char>(1+k/4+(j>=bytes-18*cols/64)));
            }
        }
        require(before==opened);
        std::istringstream empty;
        std::ostringstream out;
        for (auto width : {0u,64u,4095u,12289u})
            rejects([&]{ encoder.stream(empty,out,1,width); }, "rows");
        rejects([&]{ encoder.stream(empty,out,0,4096); }, "rows");
        rejects([&]{ encoder.stream(empty,out,12289,4096); }, "rows");
        rejects([&]{ encoder.stream(empty,out,4097,12288); }, "rows");
        rejects([&]{ encoder.stream(empty,out,1,4096); }, "truncated");
        for (auto bad : {0x7f80,0xff80,0x7fc1}) {
            auto bytes=fixture(1,4096);
            bytes[8190]=static_cast<char>(bad & 255);
            bytes[8191]=static_cast<char>(bad >> 8);
            std::istringstream input(bytes);
            rejects([&]{ encoder.stream(input,out,1,4096); }, "nonfinite");
        }
        cols=4096;
        for (unsigned bad : {0u,0x8000u,0x8001u,0x7c00u,0x7e01u,0xbc00u,0x10001u}) {
            scale=bad;
            tiles=0;
            std::istringstream input(fixture(1,cols));
            rejects([&]{ encoder.stream(input,out,1,cols); }, "scale");
            require(out.str().empty());
        }
        scale=1;
        tiles=0;
        out.setstate(std::ios::badbit);
        std::istringstream input(fixture(1,cols));
        rejects([&]{ encoder.stream(input,out,1,cols); }, "write");
    }
    require(opened==closed);
}

int main() try {
    test_mock();
    std::cout << "Trellis2 stream CPU mock passed\n";
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
#else
int main(int argc, char** argv) try {
    if (argc!=3 || std::string_view(argv[1])!="--gpu")
        throw std::invalid_argument("expected --gpu uuid:<32 hex digits>");
    quant_amd::TrellisEncoder encoder(argv[2]);
    for (unsigned width : {4096u,12288u}) {
        std::istringstream input(fixture(2,width));
        std::ostringstream out;
        auto n = encoder.stream(input,out,2,width);
        require(n==2*width/64*18 && n==out.str().size());
        std::cout << width << " ";
        constexpr char hex[]="0123456789abcdef";
        for (unsigned char c : out.str()) std::cout << hex[c>>4] << hex[c&15];
        std::cout << '\n';
    }
    std::istringstream zero(std::string(8192,'\0'));
    std::ostringstream out;
    rejects([&]{ encoder.stream(zero,out,1,4096); }, "scale");
    require(out.str().empty());
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
#endif
