#include "factor.hpp"
#include "beam.hpp"
#include "channel_gain.hpp"
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

namespace {
#ifdef TRELLIS_PROFILE
thread_local SearchPlan traced_plan;
#endif
// Optional left transform for isolated benchmarks. Each block owns
// 128 output rows and eight input columns, with one thread per butterfly.
__global__ void rotate_output(float* src, U n) {
    constexpr U signs[]={0x27f8862bu,0xa5a3564eu,0x6659fd93u,0xd6e8feb8u};
    __shared__ float tile[128][8];
    const U col=threadIdx.x%8, pair=threadIdx.x/8;
    src+=size_t(blockIdx.y)*128*n+blockIdx.x*8+col;
    #pragma unroll
    for (U part=0; part<2; ++part) {
        const U r=pair+64*part;
        tile[r][col]=((signs[r/32]>>(r%32))&1) ? -src[r*n] : src[r*n];
    }
    #pragma unroll
    for (U bit=1; bit<128; bit*=2) {
        __syncthreads();
        const U i=pair+(pair & ~(bit-1));
        float a=tile[i][col], b=tile[i+bit][col];
        tile[i][col]=a+b;
        tile[i+bit][col]=a-b;
    }
    __syncthreads();
    #pragma unroll
    for (U part=0; part<2; ++part) {
        const U r=pair+64*part;
        src[r*n]=tile[r][col]*0.08838834764831844f;
    }
}

__global__ void rotate_weights(const float* src, float* dst, U n) {
    U j=threadIdx.x, row=blockIdx.x/(n/64), group=blockIdx.x%(n/64);
    U col=j*(n/64)+group, i=col+1;
    float v=src[row*n+col];
    if (((i*2654435761u)^(i*i*2246822519u))>>31) v=-v;
    #pragma unroll
    for (U bit=1;bit<32;bit*=2) {
        float other=__shfl_xor(v,bit,32);
        v=(j&bit) ? other-v : v+other;
    }
    __shared__ float halves[64];
    halves[j]=v;
    __syncthreads();
    float partner=halves[j^32];
    dst[blockIdx.x*64+j]=((j&32) ? partner-v : v+partner)*.125f;
}

// A small row tile shares one coefficient load without reassociating
// the FMA chain inside any row. The launch uses a scalar tail fallback.
template<U R>
__device__ inline void accumulate(float (&dot)[R], const float* errors,
                                  const float* lower,U i,U n,U col) {
    float coeff=lower[i*n+col];
    #pragma unroll
    for (U r=0;r<R;++r) dot[r]=fmaf(errors[r*n+i],coeff,dot[r]);
}

template<U R>
__global__ void correct(const float* weights, const float* errors, const float* lower,
                        const float* inverse, float* target, U rows, U n, U lo) {
    const size_t expert=blockIdx.z;
    U row=blockIdx.x*R, j=threadIdx.x;
    weights+=(expert*rows+row)*n;
    errors+=(expert*rows+row)*n;
    lower+=expert*n*n;
    inverse+=expert*64*n;
    target+=expert*rows*64+j*rows+row;
    if (lo+64==n) {
        #pragma unroll
        for (U r=0;r<R;++r) target[r]=weights[r*n+lo+j];
        return;
    }
    U end=min((lo/512+1)*512,n);
    float sum[R]{};
#ifdef TRELLIS_PANEL_256
    for (U start=end;start<n;start+=256) {
        float partial[R]{};
        for (U i=start;i<min(start+256,n);++i)
            accumulate(partial,errors,lower,i,n,lo+j);
        for (U r=0;r<R;++r) sum[r]+=partial[r];
    }
#else
#ifndef TRELLIS_SCALAR_CONTROL
    #pragma unroll 8
#endif
    for (U i=end;i<n;++i) accumulate(sum,errors,lower,i,n,lo+j);
#endif
    for (U hi=end; hi>lo+64; hi-=64) {
        float dot[R]{};
        #pragma unroll 8
        for (U i=hi-64;i<hi;++i) accumulate(dot,errors,lower,i,n,lo+j);
        #pragma unroll
        for (U r=0;r<R;++r) sum[r]+=dot[r];
    }
    __shared__ float feedback[R][64];
    #pragma unroll
    for (U r=0;r<R;++r) feedback[r][j]=sum[r];
    __syncthreads();
    float delta[R]{};
    #pragma unroll 8
    for (U i=0;i<64;++i) {
        float coeff=inverse[(lo+i)*64+j];
        #pragma unroll
        for (U r=0;r<R;++r) delta[r]=fmaf(feedback[r][i],coeff,delta[r]);
    }
    #pragma unroll
    for (U r=0;r<R;++r) target[r]=weights[r*n+lo+j]+delta[r];
}

struct Encoder {
    SearchPlan plan;
    Factor factor;
    const U capacity, batch;
    Buffer<float> table, weights, errors, target;
    Buffer<Trial> trials;
#if TRELLIS_REFINE
    Buffer<Trial> refined;
#endif
    Buffer<Block> output;
    Buffer<int> invalid;
    bool ready=false;
    Encoder(U n,U rows,const float* levels,U count) : factor(n,count), capacity(rows), batch(count),
        table(4096), weights(size_t(n)*rows*count), errors(size_t(n)*rows*count),
        target(rows*64*count), trials(size_t(scale_trials)*rows*count),
#if TRELLIS_REFINE
        refined(size_t(scale_trials)*rows*count),
#endif
        output(size_t(rows)*n*count/64), invalid(1) {
        HIP_CHECK(hipMemcpy(table.p,levels,4096*sizeof(float),hipMemcpyHostToDevice));
    }
    void encode(const float* input, Block* dst, U rows, bool output_h128=false, bool refit=false) {
        if (!ready || !rows || rows>capacity || !input || !dst)
            throw std::runtime_error("Unprepared encoder or invalid input");
        // The input buffer becomes the error buffer after the basis change.
        const size_t elements=size_t(rows)*factor.n*batch;
        HIP_CHECK(hipMemcpy(errors.p,input,elements*sizeof(float),hipMemcpyHostToDevice));
        if (output_h128) {
            if (rows%128) throw std::runtime_error("Partial H128 output block");
            rotate_output<<<dim3(factor.n/8,rows/128*batch),512>>>(errors.p,factor.n);
            HIP_CHECK(hipGetLastError());
        }
        from_device(errors.p,dst,rows,nullptr,refit);
    }
    void from_device(const float* input, Block* dst, U rows, hipStream_t stream=nullptr, bool refit=false) {
#ifdef TRELLIS_PROFILE
        if (trace::timer.active) traced_plan=plan;
#endif
        U n=factor.n;
        const size_t elements=size_t(rows)*n*batch;
        rotate_weights<<<elements/64,64,0,stream>>>(input,weights.p,n);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipMemsetAsync(invalid.p,0,sizeof(int),stream));
        MARK(8);
        for (U hi=n;hi;hi-=64) {
            U lo=hi-64;
            if (rows%feedback_rows==0)
                correct<feedback_rows><<<dim3(rows/feedback_rows,1,batch),64,0,stream>>>(
                    weights.p,errors.p,factor.lower,factor.inverse,target.p,rows,n,lo);
            else
                correct<1><<<dim3(rows,1,batch),64,0,stream>>>(weights.p,errors.p,factor.lower,factor.inverse,target.p,rows,n,lo);
            HIP_CHECK(hipGetLastError());
            MARK(9);
            plan.launch(target.p,factor.diagonal+lo,table.p,trials.p,rows,n,batch,stream);
#if TRELLIS_RERANK || TRELLIS_REFINE
            const dim3 grid(rows,scale_trials,batch);
            const float* lower=factor.lower+lo*(n+1);
            vit::score<<<grid,64,0,stream>>>(target.p,factor.diagonal+lo,table.p,lower,
                                            trials.p,trials.p,rows,n);
            HIP_CHECK(hipGetLastError());
#if TRELLIS_REFINE
            // Repeat separately for every seed, keeping its original path
            // on a tie. Commit then selects among all three winners.
            vit::solve<<<grid,vit::lanes,0,stream>>>(target.p,factor.diagonal+lo,table.p,
                                                     refined.p,rows,n,trials.p);
            HIP_CHECK(hipGetLastError());
            vit::score<<<grid,64,0,stream>>>(target.p,factor.diagonal+lo,table.p,lower,
                                            refined.p,trials.p,rows,n);
            HIP_CHECK(hipGetLastError());
#endif
#endif
            MARK(10);
            commit<<<dim3(rows,1,batch),64,0,stream>>>(trials.p,table.p,weights.p,errors.p,output.p,rows,n,lo,invalid.p);
            HIP_CHECK(hipGetLastError());
            MARK(11);
        }
        if (refit) {
            reconstruct<<<elements/64,64,0,stream>>>(output.p,table.p,errors.p);
            HIP_CHECK(hipGetLastError());
            channel_gain<<<dim3((rows+3)/4,1,batch),128,0,stream>>>(
                weights.p,errors.p,factor.lower,output.p,rows,n,invalid.p);
            HIP_CHECK(hipGetLastError());
        }
        if (stream) return;
        int status;
        HIP_CHECK(hipMemcpy(&status,invalid.p,sizeof(int),hipMemcpyDeviceToHost));
        if (status) throw std::runtime_error("Invalid beam cost or FP16 scale");
        HIP_CHECK(hipMemcpy(dst,output.p,elements/64*sizeof(Block),hipMemcpyDeviceToHost));
    }
};
thread_local char message[512];
template<class Fn> const char* guard(Fn fn) noexcept {
    try { fn(); return nullptr; }
    catch (const std::exception& e) { std::snprintf(message,sizeof message,"%s",e.what()); }
    catch (...) { return "Unexpected HIP failure"; }
    return message;
}
}

#ifdef __HIP_DEVICE_COMPILE__
#define API extern "C"
#else
#define API extern "C" __declspec(dllexport)
#endif
#ifndef TRELLIS_VITERBI
#define TRELLIS_VITERBI 0
#endif
#ifdef TRELLIS_TILED
API U trellis_mode() { return TRELLIS_VITERBI; }
API U trellis_ablation() {
    U flags=0;
#if TRELLIS_RERANK
    flags|=1;
#endif
#if TRELLIS_REFINE
    flags|=2;
#endif
    return flags;
}
// Isolated path oracle. No feedback, packing or choice among scales.
#if TRELLIS_VITERBI
API const char* viterbi_probe(const float* target, const float* diagonal, const float* levels,
                              U* words, U rows, U circular) {
    const U grid=3, width=4;
    if (circular!=U(vit::circular)) return "Wrong Viterbi mode";
#else
API const char* beam_probe(const float* target, const float* diagonal, const float* levels,
                           U* words, U rows, U width, U grid) {
#endif
    return guard([&]{
        if (!target || !diagonal || !levels || !words || !rows || rows>65535 ||
            width!=TRELLIS_BEAM_WIDTH || grid!=scale_trials) throw std::runtime_error("Invalid beam probe");
        Buffer<float> x(rows*64), d(64), lut(4096);
        Buffer<Trial> out(scale_trials*rows);
        HIP_CHECK(hipMemcpy(x.p,target,rows*64*sizeof(float),hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d.p,diagonal,64*sizeof(float),hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(lut.p,levels,4096*sizeof(float),hipMemcpyHostToDevice));
        SearchPlan{}.launch(x.p,d.p,lut.p,out.p,rows,64,1,nullptr);
        std::vector<Trial> host(scale_trials*rows);
        HIP_CHECK(hipMemcpy(host.data(),out.p,host.size()*sizeof(Trial),hipMemcpyDeviceToHost));
        for (size_t i=0; i<host.size(); ++i)
            std::memcpy(words+4*i,host[i].words,sizeof(host[i].words));
    });
}
#endif
API const char* create_batch(Encoder** dst, U n, U rows, const float* levels, U count) {
    return guard([&]{
        if (!dst || !levels || !rows || rows>65535 || n>16384 || !count || count>gram_hip::max_batch ||
            size_t(n)*rows*count>UINT32_MAX || size_t(n)*n*count>UINT32_MAX)
            throw std::runtime_error("Invalid dimensions");
        *dst=new Encoder(n,rows,levels,count);
    });
}
API const char* prepare_batch(Encoder* e, const double* gram, const double* ratios, U width, U count) {
    if (!e) return "Missing encoder";
    e->ready=false;
    if (width!=U(e->factor.n) || count!=e->batch) return "Gram shape mismatch";
    return guard([&]{ e->factor.prepare(gram,ratios); e->ready=true; });
}
API const char* prepare_moments(Encoder* e, const float* raw, const U* counts, U width, U count) {
    if (!e) return "Missing encoder";
    e->ready=false;
    if (width!=U(e->factor.n) || count!=e->batch) return "Moment shape mismatch";
    return guard([&]{ e->factor.prepare_moments(raw,counts); e->ready=true; });
}
API const char* prepare_adaptive_moments(Encoder* e, const float* raw, const U* counts, U width, U count) {
    if (!e) return "Missing encoder";
    e->ready=false;
    if (width!=U(e->factor.n) || count!=e->batch) return "Moment shape mismatch";
    return guard([&]{ e->factor.prepare_moments(raw,counts,true); e->ready=true; });
}
API const char* pack_batch(Encoder* e, const float* src, Block* dst, U rows, U width, U count) {
#if TRELLIS_VITERBI == 2
    return "Circular blocks require the explicit circular encoder and decoder";
}
API const char* pack_circular(Encoder* e, const float* src, Block* dst, U rows, U width, U count) {
#endif
    if (!e) return "Missing encoder";
    if (width!=U(e->factor.n) || count!=e->batch) return "Weight shape mismatch";
    return guard([&]{ e->encode(src,dst,rows); });
}
API const char* pack_refitted(Encoder* e, const float* src, Block* dst, U rows, U width, U count, U circular) {
    if (!e || width!=U(e->factor.n) || count!=e->batch) return "Weight shape mismatch";
    if (circular!=U(TRELLIS_VITERBI==2)) return "Wrong block format";
    return guard([&]{ e->encode(src,dst,rows,false,true); });
}
API const char* pack_output_h128(Encoder* e, const float* src, Block* dst, U rows, U width, U count) {
#if TRELLIS_VITERBI == 2
    return "Circular blocks do not support output rotation";
#endif
    if (!e || width!=U(e->factor.n) || count!=e->batch) return "Weight shape mismatch";
    return guard([&]{ e->encode(src,dst,rows,true); });
}
API void destroy_encoder(Encoder* e) { delete e; }
// Test-only snapshot. The encoding path never downloads the factor.
API const char* read_batch(Encoder* e, double* out, U width, U count) {
    if (!e || !e->ready || !out || width!=U(e->factor.n) || count!=e->batch)
        return "Invalid factor snapshot";
    return guard([&]{ e->factor.read(out); });
}

API const char* create_encoder(Encoder** dst, U n, U rows, const float* levels) {
    return create_batch(dst,n,rows,levels,1);
}
API const char* prepare_encoder(Encoder* e, const double* gram, double ratio, U width) {
    return prepare_batch(e,gram,&ratio,width,1);
}
API const char* pack_encoder(Encoder* e, const float* src, Block* dst, U rows, U width) {
    return pack_batch(e,src,dst,rows,width,1);
}
API const char* read_factor(Encoder* e, double* out, U width) {
    return read_batch(e,out,width,1);
}

#if defined(TRELLIS_TILED) && TRELLIS_VITERBI != 2
#include "resident.hpp"
#ifdef TRELLIS_PROFILE
API const char* trace_start() {
    return guard([]{ trace::timer.start(4096); });
}
API const char* trace_read(float* ms,int* attrs) {
    return guard([&]{
        auto& t=trace::timer;
        t.active=false;
        for (size_t i=1;i<t.tags.size();++i) if (t.tags[i]) {
            float elapsed{};
            HIP_CHECK(hipEventElapsedTime(&elapsed,t.events[i-1],t.events[i]));
            ms[t.tags[i]]+=elapsed;
        }
        int device;
        HIP_CHECK(hipGetDevice(&device));
        hipDeviceProp_t prop{};
        HIP_CHECK(hipGetDeviceProperties(&prop,device));
        auto describe=[&](auto kernel,int threads) {
            hipFuncAttributes a{};
            HIP_CHECK(hipFuncGetAttributes(&a,reinterpret_cast<const void*>(kernel)));
            int blocks=0;
            HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,kernel,threads,0));
            *attrs++=threads;
            *attrs++=a.numRegs;
            *attrs++=a.sharedSizeBytes;
            *attrs++=a.localSizeBytes;
            *attrs++=blocks;
            *attrs++=prop.maxThreadsPerMultiProcessor;
        };
        describe(tiled_hip::update,tiled_hip::update_threads);
        describe(correct<feedback_rows>,64);
        describe(traced_plan.direct ? search<true> : search<false>,traced_plan.threads);
        describe(commit,64);
    });
}
#endif
#endif

#ifdef TRELLIS_SEARCH_PROBE
#include "search_bench.hpp"
#endif
