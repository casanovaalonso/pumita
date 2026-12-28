#pragma once

// Immutable device inputs. One upload serves multiple schedules and replays.
namespace {
struct Bank {
    U n, rows, count;
    Buffer<float> raw, input;
    std::vector<U> counts;
    Bank(U width,U height,U size,const float* moments,const float* weights,const U* samples,
         hipMemcpyKind kind=hipMemcpyHostToDevice)
        : n(width), rows(height), count(size), raw(size_t(n)*n*count),
          input(size_t(n)*rows*count), counts(samples,samples+count) {
        const size_t rawBytes=size_t(n)*n*count*sizeof(float);
        const size_t weightBytes=size_t(n)*rows*count*sizeof(float);
        if (kind==hipMemcpyDeviceToDevice) {
            // Both inputs are immutable until this constructor returns. Drain
            // the first copy even if enqueueing the second one fails.
            HIP_CHECK(hipMemcpyAsync(raw.p,moments,rawBytes,kind,nullptr));
            auto status=hipMemcpyAsync(input.p,weights,weightBytes,kind,nullptr);
            HIP_CHECK(hipStreamSynchronize(nullptr));
            HIP_CHECK(status);
        } else {
            HIP_CHECK(hipMemcpy(raw.p,moments,rawBytes,kind));
            HIP_CHECK(hipMemcpy(input.p,weights,weightBytes,kind));
        }
    }
};
}

API const char* free_memory(size_t* available,size_t* total) {
    return guard([&]{ HIP_CHECK(hipMemGetInfo(available,total)); });
}
API const char* create_bank(Bank** out,U n,U rows,U count,const float* raw,
                            const float* weights,const U* counts) {
    return guard([&]{
        if (!out || !raw || !weights || !counts || !rows || rows>65535 || !count || count>65535)
            throw std::runtime_error("Invalid resident inputs");
        *out=new Bank(gram_hip::checked_width(n),rows,count,raw,weights,counts);
    });
}
API void destroy_bank(Bank* bank) { delete bank; }
#if HIP_VERSION_MAJOR >= 7
API const char* create_device_bank(Bank** out,U n,U rows,U count,const float* raw,
                                   const float* weights,const U* counts,int device) {
    return guard([&]{
        if (!out || !raw || !weights || !counts || !rows || rows>65535 || !count || count>65535)
            throw std::runtime_error("Invalid device inputs");
        int current;
        HIP_CHECK(hipGetDevice(&current));
        for (const float* p : {raw,weights}) {
            hipPointerAttribute_t attr{};
            HIP_CHECK(hipPointerGetAttributes(&attr,p));
            if (current!=device || attr.device!=device || attr.type!=hipMemoryTypeDevice)
                throw std::runtime_error("Expected device memory on the current GPU");
        }
        *out=new Bank(gram_hip::checked_width(n),rows,count,raw,weights,counts,hipMemcpyDeviceToDevice);
    });
}
#endif
namespace {
struct Graph {
    hipGraph_t graph{};
    hipGraphExec_t executable{};
    Graph() = default;
    Graph(const Graph&) = delete;
    ~Graph() {
        if (executable) (void)hipGraphExecDestroy(executable);
        if (graph) (void)hipGraphDestroy(graph);
    }
};

struct Slot {
    Encoder engine;
    hipStream_t stream{};
    Block* packed{};
    int* info{};
    const size_t bytes;
    Slot(Bank& b,U batch,const float* table)
        : engine(b.n,b.rows,table,batch), bytes(size_t(batch)*b.rows*b.n/64*sizeof(Block)) {
        HIP_CHECK(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
        try {
            HIP_CHECK(hipHostMalloc(&packed,bytes));
            HIP_CHECK(hipHostMalloc(&info,(3*batch+1)*sizeof(int)));
        } catch (...) {
            if (packed) (void)hipHostFree(packed);
            (void)hipStreamDestroy(stream);
            throw;
        }
    }
    ~Slot() {
        (void)hipStreamSynchronize(stream);
        (void)hipHostFree(info);
        (void)hipHostFree(packed);
        (void)hipStreamDestroy(stream);
    }
    void compute(Bank& b,U first) {
        const size_t offset=size_t(first)*b.n;
        engine.factor.from_device(b.raw.p+offset*b.n,b.counts.data()+first,stream);
        engine.from_device(b.input.p+offset*b.rows,nullptr,b.rows,stream);
    }
    void record(Graph& g,Bank& b,U first) {
        HIP_CHECK(hipStreamBeginCapture(stream,hipStreamCaptureModeThreadLocal));
        try {
            compute(b,first);
        } catch (...) {
            (void)hipStreamEndCapture(stream,&g.graph);
            throw;
        }
        HIP_CHECK(hipStreamEndCapture(stream,&g.graph));
        HIP_CHECK(hipGraphInstantiate(&g.executable,g.graph,nullptr,nullptr,0));
    }
    void submit(Bank& b,U first,Graph* g) {
        if (g) HIP_CHECK(hipGraphLaunch(g->executable,stream));
        else compute(b,first);
        engine.factor.copy_status(info,stream);
        HIP_CHECK(hipMemcpyAsync(info+3*engine.batch,engine.invalid.p,sizeof(int),
                                 hipMemcpyDeviceToHost,stream));
        HIP_CHECK(hipMemcpyAsync(packed,engine.output.p,bytes,hipMemcpyDeviceToHost,stream));
    }
    void collect(Block* dst,double* lower) {
        HIP_CHECK(hipStreamSynchronize(stream));
        engine.factor.report(info);
        if (info[3*engine.batch]) throw std::runtime_error("Invalid beam cost or FP16 scale");
        std::memcpy(dst,packed,bytes);
        if (lower) engine.factor.read(lower);
    }
};

struct Schedule {
    Bank& bank;
    U batch, depth;
    std::vector<std::unique_ptr<Graph>> graphs;
    std::vector<std::unique_ptr<Slot>> slots;
    Schedule(Bank& b,U size,U streams,const float* table,bool capture,SearchPlan plan)
        : bank(b), batch(size), depth(streams) {
        for (U i=0;i<depth;++i) {
            slots.push_back(std::make_unique<Slot>(b,size,table));
            slots.back()->engine.plan=plan;
        }
        // Each chunk has its own immutable counts and device addresses.
        if (capture) for (U i=0;i<bank.count/batch;++i) {
            graphs.push_back(std::make_unique<Graph>());
            slots[i%depth]->record(*graphs.back(),b,i*batch);
        }
    }
    void run(Block* dst,double* lower) {
        const U chunks=bank.count/batch;
        for (U i=0;i<chunks+depth;++i) {
            Slot& slot=*slots[i%depth];
            if (i>=depth) {
                size_t first=size_t(i-depth)*batch;
                slot.collect(dst+first*bank.rows*bank.n/64,
                             lower ? lower+first*bank.n*bank.n : nullptr);
            }
            if (i<chunks) slot.submit(bank,i*batch,graphs.empty()? nullptr : graphs[i].get());
        }
    }
};
}
API const char* create_search_schedule(Schedule** out,Bank* bank,U batch,U depth,
                                        const float* table,U capture,U threads,U direct) {
    return guard([&]{
        if (!bank || !out || !table || !batch || batch>32 || bank->count%batch ||
            !depth || depth>4 || depth>bank->count/batch || (capture && bank->count/batch>8) ||
            size_t(bank->n)*bank->rows*batch>UINT32_MAX)
            throw std::runtime_error("Invalid resident schedule");
        const auto plan=threads || direct ? search_plan(threads,direct) : SearchPlan{};
        *out=new Schedule(*bank,batch,depth,table,capture!=0,plan);
    });
}
API const char* create_schedule(Schedule** out,Bank* bank,U batch,U depth,const float* table,U capture) {
    return create_search_schedule(out,bank,batch,depth,table,capture,0,0);
}
API void destroy_schedule(Schedule* schedule) { delete schedule; }
API const char* replay_schedule(Schedule* schedule,Block* dst,size_t bytes,double* lower,size_t factorBytes) {
    return guard([&]{
        if (!schedule || !dst) throw std::runtime_error("Missing schedule or output");
        const auto& b=schedule->bank;
        if (bytes!=size_t(b.count)*b.rows*b.n/64*sizeof(Block) ||
            (lower && factorBytes!=size_t(b.count)*b.n*b.n*sizeof(double)))
            throw std::runtime_error("Invalid output dimensions");
        schedule->run(dst,lower);
    });
}
