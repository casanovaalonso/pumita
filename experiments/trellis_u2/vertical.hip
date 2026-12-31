#include <hip/hip_runtime.h>
#include <cstdint>
// Low 13 bits identify the shared future. Store only the minimizing
// predecessor of each group. One workgroup handles a vertical column.
using U=unsigned;
constexpr int T=512,Q=8192,G=Q/(4*T);
__device__ U ix(U i){return i^((i>>5)&31);}
__device__ U step(U q, U history) {
    return (q>>2) | (((history>>(2*((q&3)+4*((q>>2)/T))))&3u)<<11);
}
__global__ __launch_bounds__(T) void solve(float* w,const float* scales,const float* lut,U* hist,
                       unsigned char* syms,float* rec, const int* order,int K,int N,int col,int start) {
    int b=blockIdx.x,t=threadIdx.x;
    const int nt=N/128,e=b/nt,row=(b%nt)*128;
    const int key=order[e*K+col];
    const int base=(e*K+col)*N+row;
    const float* x=w+base;
    unsigned char* symbols=syms+(e*K+key)*N+row;
    float* decoded=rec+(e*32+col-start)*N+row;
    const float* scale=scales+((e*K+key)/128)*N+row;
    __shared__ float costs[Q],target[128],s[128];
    __shared__ U seam,final_prev;
    __shared__ unsigned long long best;
    hist+=b*128*T;

    if(t<128){target[t]=x[t];s[t]=scale[t];}
    if(!t){best=~0ull;seam=0;}
    float v[G][4][4];
    #pragma unroll
    for(int i=0;i<G;i++)
      #pragma unroll
      for(int h=0;h<4;h++)
        #pragma unroll
        for(int j=0;j<4;j++) v[i][h][j]=lut[h*Q+(i*T+t)*4+j];
    __syncthreads();
    #pragma unroll 1
    for(int round=0;round<2;round++){
        #pragma unroll
        for(int k=0;k<16;k++)costs[ix(t+T*k)]=(!round||t+T*k==seam) ? 0.f:3e38f;
        __syncthreads();
        #pragma unroll 1
        for(int r=0;r<128;r++){
            int row=round?r:(r+64)&127;
            float a=target[row],sc=s[row];
            U save=0;
            float results[G][4];
            U parent[G][4]={};
            #pragma unroll
            for(int i=0;i<G;i++){
                #pragma unroll
                for(int h=0;h<4;h++){
                    float prev=costs[ix(t+i*T+h*(Q/4))];
                    #pragma unroll
                    for(int j=0;j<4;j++){
                        float delta=a-sc*v[i][h][j];
                        float z=prev+delta*delta;
                        if(h==0) results[i][j]=z;
                        else if(z<results[i][j]){results[i][j]=z;parent[i][j]=h;}
                    }
                }
            }
            #pragma unroll
            for(int i=0;i<G;i++)
                #pragma unroll
                for(int j=0;j<4;j++)save|=parent[i][j]<<(2*(i*4+j));
            if(round || r>=63)hist[r*T+t]=save;
            __syncthreads();
            #pragma unroll
            for(int i=0;i<G;i++)
                #pragma unroll
                for(int j=0;j<4;j++)costs[ix((i*T+t)*4+j)]=results[i][j];
            __syncthreads();
        }
        if(!round){
            unsigned long long local=~0ull;
            #pragma unroll
            for(int j=0;j<16;j++){
                U q=t+j*T;
                U h=(hist[127*T+((q>>2)%T)]>>(2*((q&3)+4*((q>>2)/T))))&3;
                auto pair=(static_cast<unsigned long long>(__float_as_uint(costs[ix(q)]))<<32)|(q+h*Q);
                local=pair<local?pair:local;
            }
            atomicMin(&best,local);
        }
        __syncthreads();
        if(t==0){
            U q=round?seam:U(best)&8191u;
            for(int j=127;j>=(round?0:64);--j) {
                U prev=round&&j==127?final_prev:step(q,hist[j*T+((q>>2)%T)]);
                if(round){
                    symbols[j]=q&3u;
                    decoded[j]=lut[((prev<<2)|(q&3u))&32767u]*s[j];
                }
                q=prev;
            }
            if(!round){seam=q; final_prev=step(q,hist[63*T+((q>>2)%T)]);}
            else if(q!=seam)decoded[0]=__builtin_nanf("");
        }
        __syncthreads();
    }
}

// Column order is local to each expert. Restore symbols in original order.
// Keep 32 sequential updates in the current panel and use GEMM for the rest.
__global__ void feedback(float* w, const float* factor,float* rec,int K,int N,int col,int start) {
    const int e=blockIdx.y,r=blockIdx.x*256+threadIdx.x;
    float* a=w+(e*K+col)*N+r;
    const float* f=factor+(e*K+col)*K+col;
    float* q=rec+(e*32+col-start)*N+r;
    float d=(*a-*q)/f[0];
    *q=d;
    for(int k=1;k<start+32-col;k++)a[k*N]-=d*f[k];
}
extern "C" __declspec(dllexport) int launch(float* w, const float* scales,const float* lut,U* hist,
                          unsigned char* syms,float* rec,const int* order,const float* factor,
                          int K,int N,int B,int start,void* stream) {
    auto st=(hipStream_t)stream;
    for(int col=start;col<start+32;col++){
        solve<<<B*(N/128),T,0,st>>>(w,scales,lut,hist,syms,rec,order,K,N,col,start);
        feedback<<<dim3(N/256,B),256,0,st>>>(w,factor,rec,K,N,col,start);
    }
    return hipGetLastError();
}
