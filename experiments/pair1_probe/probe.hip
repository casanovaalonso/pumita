// Independent HIP probe of the PAIR1 equation. See README for provenance.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <string>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <vector>

#include "pair.hpp"
__global__ void verify(U* dst, Rate r) {
    U i = blockIdx.x*blockDim.x + threadIdx.x;
    dst[i] = __builtin_bit_cast(U, decode(i,r));
}

// Each lane consumes five overlapping windows from one random word.
// No model-specific unpacking, scaling, routing or activation rotation.
template<int mode>
__global__ void probe(const U* words, const half2* lut, const float* grid, float* dst, Rate r) {
    U i = blockIdx.x*blockDim.x + threadIdx.x;
    U w = words[i];
    float sum = 0;
    #pragma unroll
    for (U j=0;j<5;++j) {
        U s = (w>>(4*j))&65535;
        float2 x;
        if constexpr (mode==2) x = make_float2(grid[s&4095],grid[(s>>2)&4095]);
        else x = __half22float2(mode==0 ? decode(s,r) : lut[s]);
        sum += x.x + 0.75f*x.y;
    }
    dst[i] = sum;
}

int main(int argc, char** argv) {
    if (argc!=3) return 2;
    check(hipSetDevice(std::stoi(argv[2])));
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop,std::stoi(argv[2])));
    std::printf("%s %s\n",prop.name,prop.gcnArchName);
    std::ifstream in(argv[1],std::ios::binary);
    in.exceptions(std::ios::failbit | std::ios::badbit);
    constexpr int n = 1<<22;
    Buffer<U> words(n), test(65536);
    Buffer<float> grid(4096), out(n);
    Buffer<half2> lut(65536);
    std::vector<U> host(n), ref(65536), got(65536);
    std::mt19937 rng(42);
    for(auto& x:host) x=rng();
    check(hipMemcpy(words.p,host.data(),4*n,hipMemcpyHostToDevice));
    in.read((char*)host.data(),4096*4);
    check(hipMemcpy(grid.p,host.data(),4096*4,hipMemcpyHostToDevice));
    Rate target{};
    for(int k=24;k<=64;k+=2) {
        Rate r{};
        in.read((char*)&r,sizeof r);
        in.read((char*)ref.data(),65536*4);
        verify<<<256,256>>>(test.p,r);
        check(hipGetLastError());
        check(hipMemcpy(got.data(),test.p,65536*4,hipMemcpyDeviceToHost));
        if(got!=ref) { std::fprintf(stderr,"Mismatch n=%d\n",k); return 1; }
        if(k==32) {
            target=r;
            check(hipMemcpy(lut.p,ref.data(),65536*4,hipMemcpyHostToDevice));
        }
    }
    std::puts("21 x 65536 pairs bit-exact");
    hipEvent_t start,stop;
    check(hipEventCreate(&start));
    check(hipEventCreate(&stop));
    auto run = [&](int m) {
        auto launch = [&]<int M>() {
            probe<M><<<n/256,256>>>(words.p,lut.p,grid.p,out.p,target);
        };
        if(m==0) launch.operator()<0>();
        if(m==1) launch.operator()<1>();
        if(m==2) launch.operator()<2>();
        check(hipGetLastError());
    };
    std::vector<U> first(n);
    for(int m=0;m<2;++m) {
        run(m);
        check(hipMemcpy(m?host.data():first.data(),out.p,n*4,hipMemcpyDeviceToHost));
    }
    if(host!=first) return 3;
    for(int j=0;j<90;++j) run(j%3);
    check(hipDeviceSynchronize());
    std::puts("round,arithmetic_us,pair_lut_us,trellis_lookup_us");
    for(int j=0;j<21;++j) {
        std::array<float,3> times{};
        for(int k=0;k<3;++k) {
            int m=(k+j)%3;
            check(hipEventRecord(start));
            for(int t=0;t<40;++t) run(m);
            check(hipEventRecord(stop));
            check(hipEventSynchronize(stop));
            float ms;
            check(hipEventElapsedTime(&ms,start,stop));
            times[m]=ms*25;
        }
        std::printf("%d,%.4f,%.4f,%.4f\n",j,times[0],times[1],times[2]);
    }
    check(hipEventDestroy(start));
    check(hipEventDestroy(stop));
}
