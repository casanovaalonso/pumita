#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
using Index=unsigned long long;
struct Plan {
 const Index* ptr;
 const int32_t* start;
 const int32_t* count;
 const int32_t* dst;
 const int32_t* tok;
 const float* input;
};
#include "src/kernels/hip/trellis_h64/u2.cuh"
extern "C" __declspec(dllexport) int project(const Index* ptr,const int* start,const int* count,
    const int* dst,const int* tok,const float* input,float* gu,float* out,int cap,int gy,void* stream){
    Plan p{ptr,start,count,dst,tok,input};
    return u2::run(p,input,gu,out,cap,gy,(hipStream_t)stream);
}
extern "C" __declspec(dllexport) int unpack(const unsigned char* bytes,uint16_t* gu,uint16_t* dn,void* stream){
    return dequant_u2(bytes,gu,dn,stream);
}
