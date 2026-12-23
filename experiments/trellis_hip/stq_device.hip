// PAIR1 K2.25 for Qwen4. Adapted from Sushi's quantize.zig.
// See sushi_pair.hpp for the pinned revision and MIT notice.
#include "common.hpp"
#include "sushi_pair.hpp"
#include <cstdio>
#include "stq_transform.hpp"
#include "stq_factor.hpp"
#include "stq_scale.hpp"
#include "stq_refit.hpp"

namespace {
using U = unsigned;
using HalfBits = unsigned short;
constexpr U capacity=256;
__global__ void order_tiles(const float* x, const U* perm, float* ordered) {
    U i=blockIdx.x*256, t=threadIdx.x;
    ordered[i+t]=x[i+perm[t]];
}

// Pair j ends at bit floor(9*(j+1)/2). Its window holds the bits
// immediately before that boundary. One thread packs a 32-bit word.
__global__ void decode_tiles(const HalfBits* codes, const U* perm, const float2* lut,
                             float* rec, U* packed) {
    const U tile=blockIdx.x, t=threadIdx.x;
    codes+=tile*128;
    const float2 pair=lut[codes[t]];
    rec[256*tile+perm[2*t]]=pair.x;
    rec[256*tile+perm[2*t+1]]=pair.y;
    if (t>=18 || !packed) return;
    U word=0;
    #pragma unroll
    for (U bit=0; bit<32; ++bit) {
        const U pos=32*t+bit;
        const U j=((pos+1)*2+8)/9-1;
        const U end=((j+1)*9)/2;
        word=(word<<1)|((codes[j]>>(end-pos-1))&1);
    }
    packed[tile*18+t]=word;
}

struct Search {
    Buffer<float2> lut{65536};
    Buffer<U> perm{256};
    Buffer<float> ordered{capacity*256};
    Buffer<HalfBits> codes{capacity*128};
    Buffer<unsigned char> back{capacity*sushi_pair_scratch_bytes};
    void operator()(const float* input, float* rec, U count, U* packed=nullptr) {
        if (!count || count>capacity) throw std::runtime_error("Invalid tile count");
        order_tiles<<<count,256>>>(input,perm.p,ordered.p);
        HIP_CHECK(hipGetLastError());
        sushi_pair<<<count,sushi_pair_threads>>>(ordered.p,lut.p,codes.p,back.p);
        HIP_CHECK(hipGetLastError());
        decode_tiles<<<count,128>>>(codes.p,perm.p,lut.p,rec,packed);
        HIP_CHECK(hipGetLastError());
    }
};

__global__ void scale_weights(float* a,float g) {
    a[blockIdx.x*256+threadIdx.x]*=g;
}

// Process panels from high to low. Preserve increasing FMA order inside
// each 128-row panel, including the final 16-row LDLQ update.
template<bool Final>
__global__ void feedback(const float* w,const float* rec,const float* l,
                         float* pending,float* tiles,U n,U m,U lo,U hi,U end) {
    const U c=blockIdx.x*128+threadIdx.x;
    const U r=lo+blockIdx.y*4;
    float acc[4];
    #pragma unroll
    for (U t=0;t<4;++t) acc[t]=pending[(r+t)*m+c];
    #pragma unroll 4
    for (U k=hi;k<end;++k) {
        const float err=w[k*m+c]-rec[k*m+c];
        #pragma unroll
        for (U t=0;t<4;++t) acc[t]=fmaf(l[k*n+r+t],err,acc[t]);
    }
    #pragma unroll
    for (U t=0;t<4;++t) {
        const U i=(r+t)*m+c;
        if constexpr (Final) tiles[(c/16)*256+(r-lo+t)*16+c%16]=w[i]+acc[t];
        else pending[i]=acc[t];
    }
}

__global__ void store_rec(float* dst,const float* tiles,U m) {
    U i=threadIdx.x;
    dst[(i/16)*m+16*blockIdx.x+i%16]=tiles[blockIdx.x*256+i];
}

void ldlq(Search& search,const float* w,const float* l,float* rec,U* packed,U n,U m) {
    Buffer<float> pending(n*m), x(16*m), y(16*m);
    HIP_CHECK(hipMemset(pending.p,0,n*m*sizeof(float)));
    for (U high=n;high;high-=128) {
        const U low=high-128;
        for (U hi=high;hi>low;hi-=16) {
            U lo=hi-16;
            feedback<true><<<dim3(m/128,4),128>>>(w,rec,l,pending.p,x.p,n,m,lo,hi,high);
            HIP_CHECK(hipGetLastError());
            search(x.p,y.p,m/16,packed+(lo/16)*(m/16)*18);
            store_rec<<<m/16,256>>>(rec+lo*m,y.p,m);
            HIP_CHECK(hipGetLastError());
        }
        if (low) {
            feedback<false><<<dim3(m/128,low/4),128>>>(w,rec,l,pending.p,nullptr,n,m,0,low,high);
            HIP_CHECK(hipGetLastError());
        }
    }
}

template<class T> void upload(T* dst,const T* src,size_t size) {
    HIP_CHECK(hipMemcpy(dst,src,size*sizeof(T),hipMemcpyHostToDevice));
}
template<class T> void download(T* dst,const T* src,size_t size) {
    HIP_CHECK(hipMemcpy(dst,src,size*sizeof(T),hipMemcpyDeviceToHost));
}
struct Capture {
    float *inner,*suh,*svh,*l,*db,*rec,*g;
    double* rotated;
};
} // namespace

#ifndef __HIP_DEVICE_COMPILE__
// Inputs and outputs are host arrays. A capture is optional and never timed.
extern "C" __declspec(dllexport)
const char* stq_encode(const float* w,const float* h,const float* signs,
                       const float2* lut,const U* perm,HalfBits* out,
                       U n,U m,Capture* debug) {
    static thread_local char message[512];
    try {
        if (!w || !h || !signs || !lut || !perm || !out ||
            !((n==2048 && m==512) || (n==512 && m==2048)))
            throw std::runtime_error("Expected a Qwen4 routed projection");
        if (debug && (!debug->inner || !debug->suh || !debug->svh || !debug->l ||
                      !debug->db || !debug->rec || !debug->g || !debug->rotated))
            throw std::runtime_error("Incomplete STQ capture");
        bool seen[256]{};
        for (U i=0;i<256;++i) {
            if (perm[i]>=256 || seen[perm[i]]) throw std::runtime_error("Bad permutation");
            seen[perm[i]]=true;
        }
        Search search;
        upload(search.lut.p,lut,65536);
        upload(search.perm.p,perm,256);
        Buffer<float> inner(n*m),l(n*n),rec(n*m);
        const U words=n*m/256*36;
        Buffer<HalfBits> payload(words+n+m);
        Buffer<float> dw(n*m),dh(n*n),ds(n+m),suh(n),svh(m),db(n*16);
        Buffer<double> rotated(n*n);
        upload(dw.p,w,n*m);
        upload(dh.p,h,n*n);
        upload(ds.p,signs,n+m);
        stq_transform::run(dw.p,dh.p,ds.p,ds.p+n,inner.p,suh.p,svh.p,rotated.p,n,m);
        if (debug) {
            download(debug->inner,inner.p,n*m);
            download(debug->suh,suh.p,n);
            download(debug->svh,svh.p,m);
            download(debug->rotated,rotated.p,n*n);
        }
        stq_factor::run(rotated.p,l.p,db.p,n);
        const float g=stq_scale::run(inner.p,n,m,search);
        if (debug) {
            download(debug->l,l.p,n*n);
            download(debug->db,db.p,n*16);
            *debug->g=g;
        }
        scale_weights<<<n*m/256,256>>>(inner.p,g);
        HIP_CHECK(hipGetLastError());
        ldlq(search,inner.p,l.p,rec.p,reinterpret_cast<U*>(payload.p),n,m);
        if (debug) download(debug->rec,rec.p,n*m);
        stq_refit::run(inner.p,rec.p,l.p,db.p,suh.p,svh.p,g,payload.p+words,payload.p+words+n,n,m);
        download(out,payload.p,words+n+m);
        return nullptr;
    } catch (const std::exception& e) {
        std::snprintf(message,sizeof message,"%s",e.what());
        return message;
    }
}
#endif
