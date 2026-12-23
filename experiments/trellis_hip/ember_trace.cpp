// Dedicated native process for dispatch capture. Run from a directory
// containing only this executable, the matching HIP runtime and probe DLL.
#include <chrono>
#include <cstdio>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

extern "C" const char* search_open(void**,unsigned,unsigned,unsigned,const float*,const float*);
extern "C" const char* search_run(void*,unsigned,unsigned,float*,size_t,void*,void*,size_t);
extern "C" void search_close(void*);

int main(int argc,char** argv) try {
    if (argc != 3) throw std::runtime_error("Expected input and output filenames");
    constexpr unsigned batch=32, rows=1024, width=512, levels=4096;
    constexpr size_t blocks=batch*rows*width/64;
    std::vector<float> input(levels+blocks*64);
    std::ifstream src(argv[1],std::ios::binary);
    if (!src.read(reinterpret_cast<char*>(input.data()),input.size()*sizeof(float)) ||
        src.peek()!=std::char_traits<char>::eof())
        throw std::runtime_error("Invalid capture input");
    void* handle=nullptr;
    if (auto error=search_open(&handle,rows,width,batch,input.data()+levels,input.data()))
        throw std::runtime_error(error);
    std::unique_ptr<void,decltype(&search_close)> bank(handle,search_close);
    std::this_thread::sleep_for(std::chrono::seconds(2));
    std::vector<char> paths(blocks*72), packed(blocks*18);
    for (int i=0;i<18;++i) {
        float times[3];
        if (auto error=search_run(handle,256,0,times,3,paths.data(),packed.data(),blocks))
            throw std::runtime_error(error);
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
    }
    std::ofstream dst(argv[2],std::ios::binary);
    dst.exceptions(std::ios::badbit | std::ios::failbit);
    dst.write(paths.data(),paths.size());
    dst.write(packed.data(),packed.size());
    dst.close();
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
