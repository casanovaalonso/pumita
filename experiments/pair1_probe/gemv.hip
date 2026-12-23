#include "pair.hpp"
#include <fstream>
#include <vector>

// Normalized 128-point Sylvester transform. Each stage reads its
// partner before any thread overwrites the preceding stage.
template<bool input>
__global__ void rotate(const float* x, const float* scale, float* y) {
    __shared__ float buf[128];
    U t = threadIdx.x, i = blockIdx.x * 128 + t;
    float v = input ? x[i]*scale[i] : x[i];
    for (U bit = 1; bit < 128; bit *= 2) {
        buf[t] = v;
        __syncthreads();
        float other = buf[t ^ bit];
        __syncthreads();
        v = (t & bit) ? other-v : v+other;
    }
    y[i] = v * 0.08838834764831844f * (input ? 1.f : scale[i]);
}

// One block per 16 outputs. One group of eight lanes sums one column.
// PAIR1 n=32 uses 16 little-endian uint32 words per 16x16 tile.
__global__ void product(const U* packed, Rate rate, const float* x, float* y, U k) {
    U lane = threadIdx.x % 8, col = threadIdx.x / 8;
    U pair = (col%8)*16 + (lane%4)*4 + 2*(col/8) + lane/4;
    U word = pair/8, shift = 28 - 4*(pair%8);
    float sum = 0;
    for (U t=0; t<k/16; ++t) {
        const U* tile = packed + (t*gridDim.x + blockIdx.x)*16;
        U prev = tile[(word+15)%16];
        U window = tile[word] >> shift;
        if (shift > 16) window |= prev << (32-shift);
        float2 w = __half22float2(decode(window & 65535, rate));
        U row = t*16 + lane*2;
        sum += w.x*x[row] + w.y*x[row+1];
    }
    for (U d=4; d; d/=2) sum += __shfl_down(sum,d,8);
    if (!lane) y[blockIdx.x*16 + col] = sum;
}

template<class T>
void upload(std::ifstream& in, Buffer<T>& device, U count) {
    std::vector<T> host(count);
    in.read(reinterpret_cast<char*>(host.data()), sizeof(T)*count);
    check(hipMemcpy(device.p,host.data(),sizeof(T)*count,hipMemcpyHostToDevice));
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    std::ifstream in(argv[1], std::ios::binary);
    U dims[3]{};
    Rate r{};
    if (!in.read(reinterpret_cast<char*>(dims),sizeof dims) ||
        !in.read(reinterpret_cast<char*>(&r),sizeof r)) return 2;
    auto [k,n,batch] = dims;
    if (!k || !n || !batch || k%128 || n%128 || k>4096 || n>4096 || batch>64) return 2;
    auto bytes = sizeof dims + sizeof r + 4ull*(k+n+k*n/16+k*batch);
    in.seekg(0,std::ios::end);
    if (in.tellg() != static_cast<std::streamoff>(bytes)) return 2;
    in.seekg(sizeof dims + sizeof r);
    in.exceptions(std::ios::failbit | std::ios::badbit);
    check(hipSetDevice(0));
    Buffer<float> su(k), sv(n), x(k*batch), a(k), b(n), out(n*batch);
    Buffer<U> packed(k*n/16);
    upload(in,su,k);
    upload(in,sv,n);
    upload(in,packed,k*n/16);
    upload(in,x,k*batch);
    for (U i=0; i<batch; ++i) {
        rotate<true><<<k/128,128>>>(x.p+i*k,su.p,a.p);
        check(hipGetLastError());
        product<<<n/16,128>>>(packed.p,r,a.p,b.p,k);
        check(hipGetLastError());
        rotate<false><<<n/128,128>>>(b.p,sv.p,out.p+i*n);
        check(hipGetLastError());
    }
    std::vector<float> result(n*batch);
    check(hipMemcpy(result.data(),out.p,result.size()*4,hipMemcpyDeviceToHost));
    std::ofstream file(argv[2],std::ios::binary);
    file.write(reinterpret_cast<char*>(result.data()),result.size()*4);
    file.close();
    return file ? 0 : 1;
}
