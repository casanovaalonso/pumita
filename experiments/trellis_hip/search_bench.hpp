#pragma once
#include <chrono>
// Isolate the same search and pack kernels as the encoder. No factorization
// or feedback. The input is the full rotated projection, with unit weights.
namespace {
static_assert(sizeof(Trial)==24);
__global__ void arrange_search(const float* rotated,float* target,U rows,U n) {
    U row=blockIdx.x, expert=blockIdx.z, lo=blockIdx.y*64, j=threadIdx.x;
    target[((size_t(blockIdx.y)*gridDim.z+expert)*64+j)*rows+row]=
        rotated[(size_t(expert)*rows+row)*n+lo+j];
}

struct SearchEvent {
    hipEvent_t value{};
    SearchEvent() { HIP_CHECK(hipEventCreate(&value)); }
    ~SearchEvent() { (void)hipEventDestroy(value); }
    SearchEvent(const SearchEvent&)=delete;
};

struct SearchBench {
    U rows,n,batch;
    size_t elements;
    Buffer<float> input,weights,target,diagonal,table;
    Buffer<Trial> trials;
    Buffer<Block> output;
    Buffer<int> invalid;
#ifdef TRELLIS_WAVE_TIMELINE
    Buffer<WaveSpan> spans{elements/64*3/32};
#endif
    SearchEvent start,stop;
    SearchBench(U r,U w,U b,const float* src,const float* levels)
        : rows(r),n(w),batch(b),elements(size_t(r)*w*b),input(elements),weights(elements),
          target(elements),diagonal(w*b),table(4096),trials(elements/64*3),
          output(elements/64),invalid(1) {
        HIP_CHECK(hipMemcpy(input.p,src,elements*sizeof(float),hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(table.p,levels,4096*sizeof(float),hipMemcpyHostToDevice));
        std::vector<float> ones(w*b,1.f);
        HIP_CHECK(hipMemcpy(diagonal.p,ones.data(),w*b*sizeof(float),hipMemcpyHostToDevice));
        rotate_weights<<<elements/64,64>>>(input.p,weights.p,n);
        HIP_CHECK(hipGetLastError());
        arrange_search<<<dim3(rows,n/64,batch),64>>>(weights.p,target.p,rows,n);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipStreamSynchronize(nullptr));
    }

    void run(SearchPlan plan,float* ms,Trial* paths,Block* packed) {
        using Clock=std::chrono::steady_clock;
#ifdef TRELLIS_WAVE_TIMELINE
        HIP_CHECK(hipMemsetAsync(spans.p,0,elements/64*3/32*sizeof(WaveSpan),nullptr));
#endif
        // A missing tail must not inherit a valid result from the prior launch.
        HIP_CHECK(hipMemsetAsync(trials.p,0xff,elements/64*3*sizeof(Trial),nullptr));
        HIP_CHECK(hipMemsetAsync(output.p,0xff,elements/64*sizeof(Block),nullptr));
        HIP_CHECK(hipStreamSynchronize(nullptr));
        auto before=Clock::now();
        HIP_CHECK(hipEventRecord(start.value));
        for (U hi=n;hi;hi-=64) {
            U lo=hi-64;
#ifdef TRELLIS_WAVE_TIMELINE
            plan.spans=spans.p+size_t(lo/64)*batch*3*(rows/32);
#endif
            plan.launch(target.p+size_t(lo)*batch*rows,diagonal.p+lo,table.p,
                        trials.p+size_t(lo/64)*batch*rows*3,rows,n,batch,nullptr);
        }
        HIP_CHECK(hipEventRecord(stop.value));
        auto submitted=Clock::now();
        HIP_CHECK(hipEventSynchronize(stop.value));
        auto done=Clock::now();
        ms[1]=std::chrono::duration<float,std::milli>(submitted-before).count();
        ms[2]=std::chrono::duration<float,std::milli>(done-submitted).count();
        HIP_CHECK(hipEventElapsedTime(ms,start.value,stop.value));
        HIP_CHECK(hipMemset(invalid.p,0,sizeof(int)));
        for (U lo=0;lo<n;lo+=64) {
            commit<<<dim3(rows,1,batch),64>>>(trials.p+size_t(lo/64)*batch*rows*3,
                    table.p,weights.p,input.p,output.p,rows,n,lo,invalid.p);
            HIP_CHECK(hipGetLastError());
        }
        int status;
        HIP_CHECK(hipMemcpy(&status,invalid.p,sizeof(int),hipMemcpyDeviceToHost));
        if (status) throw std::runtime_error("Invalid scale or cost in isolated search");
        HIP_CHECK(hipMemcpy(paths,trials.p,elements/64*3*sizeof(Trial),hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(packed,output.p,elements/64*sizeof(Block),hipMemcpyDeviceToHost));
    }
};
}

API const char* search_open(SearchBench** dst,U rows,U n,U batch,const float* input,const float* table) {
    return guard([&]{
        if (!dst || !input || !table || !rows || !batch || !n || rows>65535 || n%64 ||
            n>16384 || batch>96 || size_t(n)*rows*batch>UINT32_MAX)
            throw std::runtime_error("Invalid search input");
#ifdef TRELLIS_WAVE_TIMELINE
        int device;
        hipDeviceProp_t prop{};
        HIP_CHECK(hipGetDevice(&device));
        HIP_CHECK(hipGetDeviceProperties(&prop,device));
        if (prop.warpSize!=32 || rows%32)
            throw std::runtime_error("Wave timeline requires complete wave32 groups");
#endif
        *dst=new SearchBench(rows,n,batch,input,table);
    });
}
API void search_close(SearchBench* b) { delete b; }
#ifdef TRELLIS_WAVE_TIMELINE
API const char* read_wave_spans(SearchBench* b,WaveSpan* out,size_t count,int* limits) {
    return guard([&]{
        if (!b || !out || !limits || count!=b->elements/64*3/32)
            throw std::runtime_error("Incorrect wave buffer");
        int device;
        hipDeviceProp_t prop{};
        HIP_CHECK(hipGetDevice(&device));
        HIP_CHECK(hipGetDeviceProperties(&prop,device));
        limits[0]=prop.multiProcessorCount;
        limits[1]=prop.maxThreadsPerMultiProcessor/prop.warpSize;
        HIP_CHECK(hipMemcpy(out,b->spans.p,count*sizeof(WaveSpan),hipMemcpyDeviceToHost));
    });
}
#endif
// Exercise the device bank handoff without a model or a factorization.
API const char* search_check_bank(Bank* src) {
    return guard([&]{
        if (!src) throw std::runtime_error("Missing input bank");
        Bank copy(src->n,src->rows,src->count,src->raw.p,src->input.p,
                  src->counts.data(),hipMemcpyDeviceToDevice);
        auto compare=[](float* a,float* b,size_t count) {
            std::vector<float> x(count),y(count);
            HIP_CHECK(hipMemcpy(x.data(),a,count*sizeof(float),hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(y.data(),b,count*sizeof(float),hipMemcpyDeviceToHost));
            if (std::memcmp(x.data(),y.data(),count*sizeof(float)))
                throw std::runtime_error("Device bank copy mismatch");
        };
        compare(src->raw.p,copy.raw.p,size_t(src->count)*src->n*src->n);
        compare(src->input.p,copy.input.p,size_t(src->count)*src->n*src->rows);
    });
}
API const char* search_run(SearchBench* b,U threads,U direct,float* ms,size_t timings,
                           Trial* trials,Block* packed,size_t blocks) {
    return guard([&]{
        if (!b || !ms || timings!=3 || !trials || !packed || blocks!=b->elements/64)
            throw std::runtime_error("Invalid search buffers");
        b->run(search_plan(threads,direct),ms,trials,packed);
    });
}
API const char* search_attributes(U threads,U direct,int* attrs,char* arch,size_t length) {
    return guard([&]{
        if (!attrs || !arch || !length) throw std::runtime_error("Missing attributes");
        auto plan=search_plan(threads,direct);
        auto kernel=plan.direct ? search<true> : search<false>;
        hipFuncAttributes a{};
        HIP_CHECK(hipFuncGetAttributes(&a,reinterpret_cast<const void*>(kernel)));
        int device;
        HIP_CHECK(hipGetDevice(&device));
        hipDeviceProp_t prop{};
        HIP_CHECK(hipGetDeviceProperties(&prop,device));
        std::snprintf(arch,length,"%s %s",prop.name,prop.gcnArchName);
        attrs[0]=a.numRegs;
        attrs[1]=a.sharedSizeBytes;
        attrs[2]=a.localSizeBytes;
        attrs[3]=prop.maxThreadsPerMultiProcessor;
        HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(attrs+4,kernel,threads,0));
    });
}
