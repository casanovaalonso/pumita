// Separate translation unit for the experimental BF16 path. The reference DLL
// has no rocBLAS dependency and never sees these entry points.
#include "encoder.hip"
#include "qwen_moments.hpp"
#include <array>

namespace qwen {
constexpr U width=2048, mid=512, batch=16, max_experts=256, max_tokens=262144;
constexpr size_t matrix=size_t(width)*mid, bytes=matrix/64*sizeof(Block);
static_assert(sizeof(Block)==18 && sizeof(unsigned short)==2);

// Both streams must drain before any buffer is released on an error path.
struct Stream {
    hipStream_t s{};
    Stream() { HIP_CHECK(hipStreamCreateWithFlags(&s,hipStreamNonBlocking)); }
    Stream(const Stream&)=delete;
    ~Stream() { (void)hipStreamDestroy(s); }
};
struct Drain {
    hipStream_t produce, consume;
    ~Drain() {
        (void)hipStreamSynchronize(produce);
        if (consume) (void)hipStreamSynchronize(consume);
    }
};
struct Event {
    hipEvent_t e{};
    Event() { HIP_CHECK(hipEventCreate(&e)); }
    Event(const Event&)=delete;
    ~Event() { (void)hipEventDestroy(e); }
    void record(hipStream_t s) { HIP_CHECK(hipEventRecord(e,s)); }
    double seconds_since(const Event& start) const {
        float ms;
        HIP_CHECK(hipEventElapsedTime(&ms,start.e,e));
        return ms/1000.;
    }
};
template<class T> struct Pinned {
    T* p{};
    explicit Pinned(size_t n) { HIP_CHECK(hipHostMalloc(&p,sizeof(T)*n)); }
    Pinned(const Pinned&)=delete;
    ~Pinned() { (void)hipHostFree(p); }
};

struct Routes {
    const U* offsets;
    U longest=1;
    Routes(const U* off,const U* ids,U n_ids,U tokens,U experts) : offsets(off) {
        if (!off || !ids || !tokens || tokens>max_tokens || !experts ||
            experts>max_experts || off[0] || off[experts]!=n_ids || n_ids>tokens*8)
            throw std::runtime_error("Invalid BF16 routing geometry");
        for (U i=0;i<experts;++i) {
            U begin=off[i], end=off[i+1];
            if (end<begin || end>n_ids || end-begin>tokens)
                throw std::runtime_error("Invalid BF16 routing offsets");
            longest=std::max(longest,end-begin);
            for (U j=begin;j<end;++j)
                if (ids[j]>=tokens || (j>begin && ids[j-1]>=ids[j]))
                    throw std::runtime_error("Invalid BF16 token index");
        }
    }
};

template<class T> void upload(T* dest,const T* src,size_t count) {
    if (count) HIP_CHECK(hipMemcpy(dest,src,count*sizeof(T),hipMemcpyHostToDevice));
}

__global__ void expand(const unsigned short* src,float* dst,U count) {
    const U i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<count) dst[i]=__uint_as_float(U(src[i])<<16);
}

// Immutable BF16 inputs, uploaded once for the whole layer, including replays.
struct Inputs {
    Buffer<unsigned short> x,gu,down;
    Buffer<U> ids;
    const U* offsets;
    Inputs(const Routes& routes,const unsigned short* activations,const U* indices,
           const unsigned short* w,const unsigned short* d,U tokens,U experts)
        : x(size_t(tokens)*width), gu(2*matrix*experts), down(d ? matrix*experts : 1),
          ids(std::max(1u,routes.offsets[experts])), offsets(routes.offsets) {
        upload(x.p,activations,size_t(tokens)*width);
        upload(ids.p,indices,offsets[experts]);
        upload(gu.p,w,2*matrix*experts);
        if (d) upload(down.p,d,matrix*experts);
    }
};

struct Prepared {
    Buffer<float> gu,down,g,h;
    std::array<U,batch> counts{};
    explicit Prepared(U n,bool with_down)
        : gu(2*matrix*n),down(with_down ? matrix*n : 1),
          g(size_t(width)*width*n),h(size_t(mid)*mid*n) {}
    void prepare(const Inputs& src,QwenMoments& moments,hipStream_t s,U first,U n,bool with_down) {
        const size_t base=matrix*first;
        expand<<<2*matrix*n/256,256,0,s>>>(src.gu.p+2*base,gu.p,2*matrix*n);
        HIP_CHECK(hipGetLastError());
        if (with_down) {
            expand<<<matrix*n/256,256,0,s>>>(src.down.p+base,down.p,matrix*n);
            HIP_CHECK(hipGetLastError());
        }
        for (U i=0;i<n;++i) {
            U begin=src.offsets[first+i], count=src.offsets[first+i+1]-begin;
            counts[i]=std::max(1u,count); // Identity fallback gets unit normalization.
            moments.submit(src.x.p,src.ids.p+begin,count,gu.p+i*2*matrix,
                           g.p+size_t(i)*width*width,h.p+size_t(i)*mid*mid);
        }
    }
};

// One pair of LDLQ workspaces belongs to the consumer stream. Only the
// producer outputs and pinned receipts need double buffering.
struct Output {
    Pinned<int> info{3*batch+1};
    Pinned<unsigned char> packed;
    explicit Output(U matrices) : packed(batch*bytes*matrices) {}
    void encode(Encoder& e,const float* raw,const U* counts,const float* w,hipStream_t s) {
        e.factor.from_device(raw,counts,s,true);
        e.from_device(w,nullptr,e.capacity,s);
        e.factor.copy_status(info.p,s);
        HIP_CHECK(hipMemcpyAsync(info.p+3*batch,e.invalid.p,sizeof(int),hipMemcpyDeviceToHost,s));
        HIP_CHECK(hipMemcpyAsync(packed.p,e.output.p,
            size_t(batch)*e.capacity*e.factor.n/64*sizeof(Block),hipMemcpyDeviceToHost,s));
    }
    void check(const Encoder& e) const {
        e.factor.report(info.p);
        if (info.p[3*batch]) throw std::runtime_error("Invalid Trellis cost or scale");
    }
};

struct Receipt {
    Output gu{2},down{1};
    void submit(Encoder& a,Encoder& b,Prepared& prep,hipStream_t s) {
        gu.encode(a,prep.g.p,prep.counts.data(),prep.gu.p,s);
        down.encode(b,prep.h.p,prep.counts.data(),prep.down.p,s);
    }
};

struct Lane {
    Prepared prep{batch,true};
    Receipt out;
    Event start,ready,encoding,done;
    U first{};
    void submit(const Inputs& src,QwenMoments& moments,Encoder& a,Encoder& b,
                hipStream_t produce,hipStream_t consume,U offset,Receipt& repeat) {
        first=offset;
        start.record(produce);
        prep.prepare(src,moments,produce,first,batch,true);
        ready.record(produce);
        HIP_CHECK(hipStreamWaitEvent(consume,ready.e,0));
        encoding.record(consume);
        out.submit(a,b,prep,consume);
        // Same immutable moments, weights and sample counts as the first pass.
        if (!offset) repeat.submit(a,b,prep,consume);
        done.record(consume);
    }
    void collect(const Encoder& a,const Encoder& b,unsigned char* dst,double* stats,
                 const Receipt& repeat) {
        HIP_CHECK(hipEventSynchronize(done.e));
        out.gu.check(a);
        out.down.check(b);
        if (!first) {
            repeat.gu.check(a);
            repeat.down.check(b);
            if (std::memcmp(out.gu.packed.p,repeat.gu.packed.p,2*batch*bytes) ||
                std::memcmp(out.down.packed.p,repeat.down.packed.p,batch*bytes))
                throw std::runtime_error("First batch changed on replay");
        }
        stats[0]+=ready.seconds_since(start);
        stats[1]+=done.seconds_since(encoding);
        for (U i=0;i<batch;++i) {
            auto dest=dst+size_t(first+i)*3*bytes;
            std::memcpy(dest,out.gu.packed.p+i*2*bytes,2*bytes);
            std::memcpy(dest+2*bytes,out.down.packed.p+i*bytes,bytes);
        }
    }
};
} // namespace qwen

API const char* qwen_pack(const unsigned short* x,const U* ids,const U* offsets,U n_ids,
                          U tokens,U experts,const unsigned short* gu,const unsigned short* down,
                          const float* table,U depth,unsigned char* dst,size_t capacity,double* stats) {
    using namespace qwen;
    return guard([&]{
        if (!x || !gu || !down || !table || !dst || !stats || depth<1 || depth>2 ||
            experts!=max_experts || capacity!=size_t(experts)*3*bytes)
            throw std::runtime_error("Invalid Qwen4 pipeline arguments");
        Routes routes(offsets,ids,n_ids,tokens,experts);
        Stream produce,consume;
        Inputs src(routes,x,ids,gu,down,tokens,experts);
        QwenMoments moments(produce.s,width,mid,routes.longest);
        Encoder a(width,2*mid,table,batch),b(mid,width,table,batch);
        Receipt repeat;
        std::vector<std::unique_ptr<Lane>> lanes;
        for (U i=0;i<depth;++i) lanes.push_back(std::make_unique<Lane>());
        Drain drain{produce.s,consume.s};
        stats[0]=stats[1]=0;
        const U jobs=experts/batch;
        for (U i=0;i<jobs+depth;++i) {
            auto& lane=*lanes[i%depth];
            if (i>=depth) lane.collect(a,b,dst,stats,repeat);
            if (i<jobs) lane.submit(src,moments,a,b,produce.s,consume.s,i*batch,repeat);
        }
    });
}

// Diagnostic only. Do not copy Grams back in the timed path.
API const char* qwen_grams(const unsigned short* x,const U* ids,const U* offsets,U n_ids,
                           U tokens,U experts,const unsigned short* gu,float* g,float* h) {
    using namespace qwen;
    return guard([&]{
        if (!x || !gu || !g || !h || experts>batch)
            throw std::runtime_error("Invalid Qwen4 probe arguments");
        Routes routes(offsets,ids,n_ids,tokens,experts);
        Stream produce;
        Inputs src(routes,x,ids,gu,nullptr,tokens,experts);
        QwenMoments moments(produce.s,width,mid,routes.longest);
        Prepared prep(experts,false);
        Drain drain{produce.s,nullptr};
        prep.prepare(src,moments,produce.s,0,experts,false);
        HIP_CHECK(hipStreamSynchronize(produce.s));
        HIP_CHECK(hipMemcpy(g,prep.g.p,size_t(experts)*width*width*sizeof(float),hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h,prep.h.p,size_t(experts)*mid*mid*sizeof(float),hipMemcpyDeviceToHost));
    });
}
